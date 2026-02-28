import os
import torch
import numpy as np
import logging
from typing import List, Dict, Any

# ---------------------------------------------------------------------------
# Compatibility shim: pyannote.audio 3.1 was written against huggingface_hub
# < 0.21 which accepted `use_auth_token` in hf_hub_download / model_info / etc.
# huggingface_hub >= 0.21 removed that kwarg (renamed to `token`).
# We monkey-patch the affected functions BEFORE importing pyannote so that any
# internal call that passes `use_auth_token=...` is transparently remapped.
# ---------------------------------------------------------------------------
import huggingface_hub as _hf_hub
import functools as _functools

def _compat_wrapper(fn):
    @_functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if "use_auth_token" in kwargs:
            # Remap the deprecated kwarg to the current one
            kwargs.setdefault("token", kwargs.pop("use_auth_token"))
        return fn(*args, **kwargs)
    return wrapper

# Patch every affected huggingface_hub function that pyannote calls
for _fn_name in ("hf_hub_download", "model_info", "snapshot_download"):
    if hasattr(_hf_hub, _fn_name):
        setattr(_hf_hub, _fn_name, _compat_wrapper(getattr(_hf_hub, _fn_name)))

# Also patch the function in the hf_hub module that pyannote imports directly
import huggingface_hub.file_download as _fd
if hasattr(_fd, "hf_hub_download"):
    _fd.hf_hub_download = _compat_wrapper(_fd.hf_hub_download)
# ---------------------------------------------------------------------------

from pyannote.audio import Pipeline
from config import SAMPLE_RATE

logger = logging.getLogger(__name__)


class BlindDiarizer:
    """
    Identifies distinct speakers in an audio segment without prior enrollment.
    Uses pyannote.audio speaker diarization pipeline (pyannote/speaker-diarization-3.1).

    Processing flow:
    1. Receives a complete speech segment (numpy float32 array, 16kHz mono).
    2. Runs pyannote diarization to identify speakers and timestamps.
    3. Splits the segment into per-speaker audio slices.
    4. Returns a list of dicts: {speaker, start, end, audio_slice}
    """

    def __init__(self):
        # HuggingFace token — required to pull gated pyannote models.
        # Accept licenses at:
        #   https://hf.co/pyannote/speaker-diarization-3.1
        #   https://hf.co/pyannote/segmentation-3.0
        self.hf_token = os.getenv("HF_TOKEN")

        if not self.hf_token or self.hf_token == "your_huggingface_token_here":
            raise ValueError(
                "HF_TOKEN is missing or invalid in .env. "
                "pyannote.audio requires a valid HuggingFace token."
            )

        # Set env var so the patched wrapper (above) and any other internal
        # huggingface_hub path can pick up the token automatically.
        os.environ["HUGGING_FACE_HUB_TOKEN"] = self.hf_token
        os.environ["HF_TOKEN"] = self.hf_token  # newer hf_hub reads this too

        logger.info("Loading pyannote diarization pipeline...")
        try:
            self.pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=self.hf_token  # passes through compat shim above
            )

            # Use GPU when available; CPU fallback for local dev.
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.pipeline.to(self.device)
            logger.info(f"Diarization pipeline loaded on {self.device}.")

        except Exception as e:
            logger.error(
                f"Failed to load pyannote pipeline. "
                f"Did you accept the HF license for both models? Error: {e}"
            )
            raise

    def diarize(self, segment: np.ndarray) -> List[Dict[str, Any]]:
        """
        Diarizes a continuous audio segment and splits it by speaker.

        Args:
            segment: 1D float32 numpy array at 16kHz.

        Returns:
            List of dicts with keys: speaker, start, end, audio_slice.
            Falls back to a single UNKNOWN entry if diarization produces nothing.
        """
        if segment is None or len(segment) == 0:
            return []

        # Pyannote expects {"waveform": Tensor(channels, samples), "sample_rate": int}
        waveform = torch.from_numpy(segment).unsqueeze(0).float()

        try:
            diarization = self.pipeline(
                {"waveform": waveform, "sample_rate": SAMPLE_RATE}
            )
        except Exception as e:
            logger.error(f"Diarization inference failed: {e}")
            return []

        speaker_slices = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            start_sec = turn.start
            end_sec = turn.end

            # Convert time → sample indices, bounded to avoid off-by-one on last chunk
            start_sample = max(0, int(start_sec * SAMPLE_RATE))
            end_sample = min(len(segment), int(end_sec * SAMPLE_RATE))

            audio_slice = segment[start_sample:end_sample]

            if len(audio_slice) > 0:
                speaker_slices.append({
                    "speaker": speaker,
                    "start": start_sec,
                    "end": end_sec,
                    "audio_slice": audio_slice,
                })

        # Fallback: VAD triggered but diarizer found no speakers (e.g., very short clip)
        if not speaker_slices:
            logger.warning("Diarization found no speakers — falling back to UNKNOWN.")
            speaker_slices.append({
                "speaker": "UNKNOWN",
                "start": 0.0,
                "end": len(segment) / SAMPLE_RATE,
                "audio_slice": segment,
            })

        return speaker_slices
