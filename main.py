import os
import sys
import signal
import logging
import argparse
from datetime import datetime

import numpy as np
from dotenv import load_dotenv

from config import CHUNK_SIZE, SAMPLE_RATE
from database.db import init_db, create_session, save_transcript, save_alert, close_session
from export.session_exporter import SessionExporter
from ingestion.live_capture import LiveAudioCapture
from ingestion.file_capture import FileAudioCapture
from vad.silero_vad import SileroVAD
from diarization.diarizer import BlindDiarizer
from transcription.whisper_engine import WhisperEngine
from detection.keyword_matcher import KeywordMatcher
from alerts.telegram_alert import TelegramAlert
from alerts.discord_alert import DiscordAlert

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("pipeline.log")
    ]
)
logger = logging.getLogger("MainPipeline")

# Global variables for shutdown handler
session_id = None
capture = None
speakers_seen = set()

def shutdown_handler(sig, frame):
    """
    Handles clean shutdown on Ctrl+C (SIGINT).
    Strict shutdown order: capture.stop() -> close_session() -> export_session().
    """
    global session_id, capture, speakers_seen
    print("\n" + "="*50)
    logger.info("Shutdown signal received. Finalizing session...")
    
    if capture:
        capture.stop()
        logger.info("Audio capture stopped.")
        
    if session_id:
        try:
            # close_session() updates ended_at and total_speakers
            close_session(session_id)
            logger.info(f"Session {session_id} closed in database.")
            
            # export_session queries ending_at, so must come after close_session
            export_path = f"logs/session_{session_id}_transcript.docx"
            os.makedirs("logs", exist_ok=True)
            
            exporter = SessionExporter()
            exporter.export(session_id, export_path)
            logger.info(f"Exported transcript to {export_path}")
        except Exception as e:
            logger.error(f"Error during shutdown: {e}")
            
    logger.info("System shutdown complete. Goodbye!")
    print("="*50)
    sys.exit(0)

# Register signal handler
signal.signal(signal.SIGINT, shutdown_handler)


def main():
    global session_id, capture, speakers_seen
    
    # 1. Parse Arguments
    parser = argparse.ArgumentParser(description="Real-Time Transcription and Keyword Alert System")
    parser.add_argument("mode", choices=["live", "file"], help="Audio source: 'live' (mic) or 'file'")
    parser.add_argument("--path", help="Path to video/audio file (required if mode is 'file')")
    parser.add_argument("--name", help="Optional session name")
    args = parser.parse_args()

    if args.mode == "file" and not args.path:
        parser.error("The --path argument is required for 'file' mode.")

    # 2. Initialization Order (Strict)
    load_dotenv()
    
    # a. Init DB connection and tables
    init_db()
    
    # b. Session Metadata
    name = args.name or f"Session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    session_id = create_session(name, args.mode, args.path)
    
    # c. Components
    logger.info("Initializing pipeline components...")
    
    if args.mode == "live":
        capture = LiveAudioCapture()
    else:
        capture = FileAudioCapture(args.path)

    vad = SileroVAD()
    diarizer = BlindDiarizer()
    whisper = WhisperEngine()
    matcher = KeywordMatcher()
    telegram = TelegramAlert()
    discord = DiscordAlert()
    
    def process_segment(segment_audio: np.ndarray):
        """Helper to run the pipeline for a single speech segment."""
        # Step 3: Diarization
        logger.info(f"Diarizing speech segment ({len(segment_audio)/SAMPLE_RATE:.2f}s)...")
        speaker_slices = diarizer.diarize(segment_audio)
        if not speaker_slices:
            return
            
        for slice_data in speaker_slices:
            speaker_label = slice_data['speaker']
            speakers_seen.add(speaker_label)
            
            # Step 4: Transcription
            logger.info(f"Transcribing {speaker_label} slice...")
            result = whisper.transcribe(slice_data['audio_slice'])
            text = result['text']
            latency = result['latency_ms']
            confidence = result['confidence']
            
            if not text:
                continue
                
            # Step 5: Save Transcript (DB)
            tx_id = save_transcript(
                session_id, 
                speaker_label, 
                text, 
                duration_ms=int(len(slice_data['audio_slice']) / SAMPLE_RATE * 1000),
                confidence=confidence
            )
            
            logger.info(f"TRANSCRIPT: [{speaker_label}] {text} (conf={confidence:.2f}, {latency}ms)")
            
            # Step 6: Keyword Matching
            matches = matcher.check(text)
            
            # Step 7: Alerts (DB + Delivery)
            for match in matches:
                save_alert(session_id, tx_id, match['keyword'], match['score'], match['text'])
                telegram.send(match, speaker_label, text)
                discord.send(match, speaker_label, text)

    capture.start()
    logger.info(f"Pipeline active. Processing: {name} (ID: {session_id})")
    
    # 3. Main Pipeline Loop (Strict Order)
    try:
        while True:
            # Step 1: Capture
            chunk = capture.get_chunk()
            
            # EOF / Timeout Handling
            if chunk is None or len(chunk) == 0:
                if args.mode == "file":
                    logger.info("End of file reached. Flushing buffers...")
                    final_segment = vad.flush()
                    if final_segment is not None:
                        process_segment(final_segment)
                    break
                continue
            
            # Step 2: VAD (Voice Activity Detection)
            segment = vad.process_chunk(chunk)
            if segment is not None:
                process_segment(segment)

        logger.info("File processing complete.")
        # Trigger shutdown sequence manually since we reached EOF
        shutdown_handler(None, None)

    except KeyboardInterrupt:
        # shutdown_handler will take care of it via SIGINT
        pass
    except Exception as e:
        logger.error(f"FATAL ERROR in pipeline loop: {e}")
        import traceback
        traceback.print_exc()
        # Still try to cleanup
        shutdown_handler(None, None)

if __name__ == "__main__":
    main()
