import time
import logging
from typing import Dict, Any

import numpy as np
from faster_whisper import WhisperModel

from config import WHISPER_MODEL, WHISPER_DEVICE, SAMPLE_RATE

logger = logging.getLogger(__name__)


class WhisperEngine:
    """
    Wrapper around faster-whisper for speech-to-text transcription.

    Architecture decisions (non-negotiable):
    - Model:        "small" — best accuracy/latency balance on CPU
    - compute_type: "int8" on CPU, "float16" on GPU
      faster-whisper runs 4x faster than standard Whisper at identical accuracy.
    - beam_size:    5 (default) — good accuracy without excessive latency
    - vad_filter:   False — we already did VAD upstream with Silero; redundant here
    """

    def __init__(self, model_size: str = WHISPER_MODEL, device: str = WHISPER_DEVICE):
        # Resolve device: "auto" → pick GPU if available, else CPU
        if device == "auto":
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # compute_type: int8 is best for CPU (4-bit quantised inference).
        # float16 is preferred on GPU for memory efficiency + speed.
        self.compute_type = "float16" if self.device == "cuda" else "int8"

        logger.info(
            f"Loading faster-whisper model '{model_size}' "
            f"on {self.device} with compute_type={self.compute_type}..."
        )
        try:
            self.model = WhisperModel(
                model_size,
                device=self.device,
                compute_type=self.compute_type,
            )
            logger.info("faster-whisper model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load faster-whisper model: {e}")
            raise

    def transcribe(self, audio_slice: np.ndarray) -> Dict[str, Any]:
        """
        Transcribes a single audio slice produced by the diarizer.

        Args:
            audio_slice: 1D float32 numpy array at 16kHz, normalised to [-1.0, 1.0].

        Returns:
            Dict with keys:
            - "text":       str  — full joined transcript
            - "confidence": float — mean per-segment avg_logprob mapped to [0, 1]
            - "latency_ms": int  — wall-clock inference time in milliseconds
        """
        if audio_slice is None or len(audio_slice) == 0:
            return {"text": "", "confidence": 0.0, "latency_ms": 0}

        # faster-whisper expects float32 numpy array at 16kHz.
        # Since the pipeline already guarantees that format, no conversion needed.
        start_time = time.perf_counter()

        try:
            segments, info = self.model.transcribe(
                audio_slice,
                beam_size=5,
                # vad_filter=False: we already handled VAD with Silero upstream.
                # Enabling it here would redundantly re-run VAD and add latency.
                vad_filter=False,
                language=None,   # auto-detect language per segment
                condition_on_previous_text=False,  # avoid hallucination on short clips
            )

            # Consume the generator — segments are lazy in faster-whisper
            text_parts = []
            confidence_scores = []
            for segment in segments:
                text_parts.append(segment.text.strip())
                # avg_logprob is in (-inf, 0]; map to [0, 1] via exp()
                confidence_scores.append(float(np.exp(segment.avg_logprob)))

        except Exception as e:
            logger.error(f"Transcription inference failed: {e}")
            return {"text": "", "confidence": 0.0, "latency_ms": 0}

        latency_ms = int((time.perf_counter() - start_time) * 1000)
        text = " ".join(text_parts).strip()
        confidence = float(np.mean(confidence_scores)) if confidence_scores else 0.0

        logger.debug(
            f"Transcribed {len(audio_slice)/SAMPLE_RATE:.2f}s audio → "
            f'"{text[:60]}..." | conf={confidence:.3f} | latency={latency_ms}ms'
        )

        return {
            "text": text,
            "confidence": confidence,
            "latency_ms": latency_ms,
        }
