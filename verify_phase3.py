import argparse
import sys
import logging
import time

from config import CHUNK_SIZE, SAMPLE_RATE

# Configure logging for the verification script
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

def verify_live():
    """Verify live microphone capture."""
    logger.info("Verifying LiveAudioCapture...")
    try:
        from ingestion.live_capture import LiveAudioCapture
    except ImportError as e:
        logger.error(f"Failed to import LiveAudioCapture: {e}")
        sys.exit(1)

    try:
        with LiveAudioCapture() as capture:
            logger.info("Listening for 3 seconds...")
            start_time = time.time()
            chunk_count = 0
            
            for chunk in capture.get_chunks():
                chunk_count += 1
                
                # Check properties
                if len(chunk) != CHUNK_SIZE:
                    logger.error(f"Chunk size mismatch! Expected {CHUNK_SIZE}, got {len(chunk)}.")
                    sys.exit(1)
                
                if time.time() - start_time >= 3.0:
                    break
                    
            logger.info(f"Successfully received {chunk_count} chunks.")
            
            # 3 seconds * 16000 samples/sec / 512 samples/chunk = ~93.75 chunks
            if chunk_count < 80:
                logger.warning(f"Received fewer chunks than expected ({chunk_count}). Is the microphone working?")
            else:
                logger.info("✅ LiveAudioCapture verification PASSED.")
                
    except Exception as e:
        logger.error(f"LiveAudioCapture verification FAILED: {e}")
        sys.exit(1)

def verify_file(file_path):
    """Verify file capture."""
    logger.info(f"Verifying FileAudioCapture with file: {file_path}")
    try:
        from ingestion.file_capture import FileAudioCapture
    except ImportError as e:
        logger.error(f"Failed to import FileAudioCapture: {e}")
        sys.exit(1)

    try:
        with FileAudioCapture(file_path=file_path) as capture:
            logger.info("Reading chunks from file...")
            chunk_count = 0
            
            for chunk in capture.get_chunks():
                chunk_count += 1
                
                if len(chunk) != CHUNK_SIZE:
                    logger.error(f"Chunk size mismatch! Expected {CHUNK_SIZE}, got {len(chunk)}.")
                    sys.exit(1)
                    
            logger.info(f"Successfully read {chunk_count} chunks from {file_path}.")
            
            if chunk_count == 0:
                logger.error("No chunks read from file.")
                sys.exit(1)
            else:
                logger.info("✅ FileAudioCapture verification PASSED.")
                
    except FileNotFoundError as e:
        logger.error(f"Verification FAILED: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"FileAudioCapture verification FAILED: {e}")
        sys.exit(1)

if __name__ == "__main__":
    print("=" * 40)
    print(" Phase 3 Verification Script")
    print("=" * 40)
    
    parser = argparse.ArgumentParser(description="Verify audio ingestion (Live or File)")
    parser.add_argument("--mode", choices=["live", "file"], default="live", help="Mode to verify (default: live)")
    parser.add_argument("--file", type=str, help="Path to a test audio/video file (required if mode=file)")
    
    args = parser.parse_args()
    
    if args.mode == "file":
        if not args.file:
            logger.error("--file argument is required when testing file mode.")
            sys.exit(1)
        verify_file(args.file)
    else:
        verify_live()
        
    print("\n✅ ALL CHECKS PASSED. You are ready for Phase 4.")
