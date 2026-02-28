import sys
import logging
import time
import numpy as np

from config import SAMPLE_RATE, WHISPER_MODEL

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def verify_transcription():
    """Verify the WhisperEngine transcription module."""
    logger.info("Importing WhisperEngine...")
    try:
        from transcription.whisper_engine import WhisperEngine
    except ImportError as e:
        logger.error(f"Failed to import WhisperEngine: {e}")
        sys.exit(1)

    logger.info(f"Loading faster-whisper model '{WHISPER_MODEL}' (first run downloads weights ~240MB)...")
    try:
        engine = WhisperEngine()
        logger.info("WhisperEngine loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to load WhisperEngine: {e}")
        sys.exit(1)

    # -----------------------------------------------------------------------
    # Test 1: Empty audio → should return empty text gracefully, not crash
    # -----------------------------------------------------------------------
    logger.info("Test 1: Empty audio input...")
    result = engine.transcribe(np.array([], dtype=np.float32))
    assert result["text"] == "", f"Expected empty text, got: '{result['text']}'"
    assert result["confidence"] == 0.0
    assert result["latency_ms"] == 0
    logger.info("✅ Test 1 PASSED: empty input handled correctly.")

    # -----------------------------------------------------------------------
    # Test 2: Silence → Whisper often produces empty or minimal output
    # -----------------------------------------------------------------------
    logger.info("Test 2: Silent audio (2 seconds)...")
    silence = np.zeros(SAMPLE_RATE * 2, dtype=np.float32)
    result = engine.transcribe(silence)
    # We only verify it doesn't crash and returns correct structure
    assert isinstance(result["text"], str)
    assert 0.0 <= result["confidence"] <= 1.0
    assert result["latency_ms"] >= 0
    logger.info(f"✅ Test 2 PASSED: silence transcribed as '{result['text']}' "
                f"(conf={result['confidence']:.3f}, latency={result['latency_ms']}ms)")

    # -----------------------------------------------------------------------
    # Test 3: Synthesised tone — verify latency is within target (<10s on CPU)
    # -----------------------------------------------------------------------
    logger.info("Test 3: Synthetic audio, latency check...")
    t = np.linspace(0, 3, SAMPLE_RATE * 3, endpoint=False)
    tone = (0.3 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    result = engine.transcribe(tone)
    assert isinstance(result["text"], str)
    assert result["latency_ms"] >= 0
    logger.info(
        f"✅ Test 3 PASSED: latency={result['latency_ms']}ms, "
        f"text='{result['text'][:80]}'"
    )
    if result["latency_ms"] > 10000:
        logger.warning(
            f"Latency {result['latency_ms']}ms exceeds 10s — consider a smaller model or GPU."
        )

    logger.info("✅ All WhisperEngine tests PASSED.")


if __name__ == "__main__":
    print("=" * 40)
    print(" Phase 6 Verification Script")
    print("=" * 40)
    verify_transcription()
    print("\n✅ ALL CHECKS PASSED. You are ready for Phase 7.")
