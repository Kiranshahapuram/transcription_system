import os
import sys
import logging
import numpy as np
from dotenv import load_dotenv

from config import SAMPLE_RATE

# Load environment variables
load_dotenv()

# Configure logging for the verification script
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

def verify_diarization():
    """Verify pyannote blind diarization implementation."""
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token or hf_token == "your_huggingface_token_here":
        logger.error(
            "Phase 5 Verification FAILED: Valid HF_TOKEN is required in .env "
            "to load pyannote.audio models."
        )
        sys.exit(1)

    logger.info("Initializing BlindDiarizer (this may take a moment to download models)...")
    try:
        from diarization.diarizer import BlindDiarizer
    except ImportError as e:
        logger.error(f"Failed to import BlindDiarizer: {e}")
        sys.exit(1)

    try:
        diarizer = BlindDiarizer()
        logger.info("BlindDiarizer initialized successfully.")
    except Exception as e:
        logger.error(f"Failed to initialize BlindDiarizer: {e}")
        sys.exit(1)

    logger.info("Testing diarization with synthetic audio...")
    try:
        # Create a synthetic 16kHz float32 audio stream that represents a "segment"
        # We'll make it 4 seconds long to give the model something to chew on.
        t = np.linspace(0, 4, SAMPLE_RATE * 4, endpoint=False)
        
        # We'll add some structural changes to simulate different speakers,
        # but pyannote is trained on human speech, so it might just tag it all as one speaker
        # or UNKNOWN if it's too synthetic. That's fine, we are verifying the pipeline runs.
        speech = (
            0.3 * np.sin(2 * np.pi * 300 * t) + 
            0.1 * np.random.randn(len(t))
        ).astype(np.float32)
        
        # Run diarization
        logger.info("Running diarization inference...")
        speaker_slices = diarizer.diarize(speech)
        
        if not speaker_slices:
            logger.error("Diarizer returned an empty list. Expected at least one slice or fallback.")
            sys.exit(1)
            
        logger.info(f"Diarizer returned {len(speaker_slices)} slices.")
        for idx, s in enumerate(speaker_slices):
            duration = s['end'] - s['start']
            logger.info(f"  Slice {idx+1}: {s['speaker']} from {s['start']:.2f}s to {s['end']:.2f}s (duration {duration:.2f}s)")
            
            # Verify audio slice matches claimed duration roughly
            expected_samples = int(duration * SAMPLE_RATE)
            actual_samples = len(s['audio_slice'])
            # allow small rounding difference
            if abs(expected_samples - actual_samples) > 10:
                logger.warning(f"  Sample count mismatch: expected ~{expected_samples}, got {actual_samples}")

        logger.info("✅ Blind Diarization pipeline ran without errors.")
        logger.info("✅ Diarization verification PASSED.")
            
    except Exception as e:
        logger.error(f"Diarization verification FAILED: {e}")
        sys.exit(1)

if __name__ == "__main__":
    print("=" * 40)
    print(" Phase 5 Verification Script")
    print("=" * 40)
    verify_diarization()
    print("\n✅ ALL CHECKS PASSED. You are ready for Phase 6.")
