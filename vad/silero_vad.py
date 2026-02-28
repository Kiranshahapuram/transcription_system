import numpy as np
import torch
import logging
from typing import Optional

from config import SAMPLE_RATE, VAD_THRESHOLD, MIN_SPEECH_MS

logger = logging.getLogger(__name__)

class SileroVAD:
    """
    Wrapper for Silero Voice Activity Detection (VAD).
    
    Processes 512-sample audio chunks and accumulates them into a buffer.
    When a continuous speech segment ends (followed by silence), the 
    completed segment is returned for downstream transcription.
    
    - Silero VAD threshold: configured in config.py (default 0.5)
    - Minimum speech duration required to return a segment: configured in config.py
    """
    def __init__(self, 
                 sample_rate: int = SAMPLE_RATE, 
                 threshold: float = VAD_THRESHOLD,
                 min_speech_ms: int = MIN_SPEECH_MS):
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.min_speech_ms = min_speech_ms
        
        # We need a small silence duration to consider a speech segment "ended"
        # 500ms of silence signals the end of an utterance.
        self.silence_patience_ms = 500
        
        # Buffer to accumulate the current speech segment
        self.audio_buffer = []
        
        # State tracking
        self.is_speaking = False
        self.silence_duration_ms = 0
        self.speech_duration_ms = 0
        
        # Load the Silero VAD model from PyTorch Hub
        logger.info("Loading Silero VAD model...")
        try:
            # We use snakers4/silero-vad version 5.1 (or latest 5.x)
            # trust_repo=True is often required for newer PyTorch/hub versions
            self.model, utils = torch.hub.load(
                repo_or_dir='snakers4/silero-vad',
                model='silero_vad',
                force_reload=False,
                trust_repo=True
            )
            # Utility functions provided by Silero
            (self.get_speech_timestamps,
             self.save_audio,
             self.read_audio,
             self.VADIterator,
             self.collect_chunks) = utils
            
            logger.info("Silero VAD model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load Silero VAD model: {e}")
            raise

    def process_chunk(self, chunk: np.ndarray) -> Optional[np.ndarray]:
        """
        Processes a single audio chunk (expected 512 samples, float32, 16kHz).
        
        Args:
            chunk: Numpy array of shape (512,)
            
        Returns:
            If a complete speech segment has just ended, returns the collected
            audio segment as a numpy array. Otherwise, returns None.
        """
        # Ensure chunk is float32 and convert to tensor
        # We copy() to avoid "non-writable" warnings from PyTorch
        tensor_chunk = torch.from_numpy(chunk.copy()).float()
        
        # Model expects batch dimension: shape (batch_size, num_samples)
        tensor_chunk = tensor_chunk.unsqueeze(0)
        
        # Calculate speech probability for this chunk
        with torch.no_grad():
            speech_prob = self.model(tensor_chunk, self.sample_rate).item()
            
        # Calculate duration of this chunk in milliseconds
        chunk_ms_duration = (len(chunk) / self.sample_rate) * 1000

        if speech_prob >= self.threshold:
            # Speech detected
            if not self.is_speaking:
                self.is_speaking = True
                logger.debug("Speech started.")
            
            self.silence_duration_ms = 0
            self.speech_duration_ms += chunk_ms_duration
            self.audio_buffer.append(chunk)
            
        else:
            # Silence detected
            if self.is_speaking:
                self.silence_duration_ms += chunk_ms_duration
                self.audio_buffer.append(chunk)  # Include a bit of trailing silence
                
                if self.silence_duration_ms >= self.silence_patience_ms:
                    # Speech segment has ended due to prolonged silence
                    logger.debug(f"Speech ended. Segment duration: {self.speech_duration_ms:.1f}ms")
                    
                    segment = None
                    if self.speech_duration_ms >= self.min_speech_ms:
                        # Segment is valid (long enough)
                        segment = np.concatenate(self.audio_buffer)
                    else:
                        logger.debug("Speech segment too short, discarding.")
                        
                    self._reset_state()
                    return segment
            else:
                # Continuous silence, ignore the chunk
                pass
                
        return None

    def flush(self) -> Optional[np.ndarray]:
        """
        Force-returns the current audio buffer if it contains valid speech.
        Useful at the end of a file or stream.
        """
        if not self.audio_buffer:
            return None
            
        segment = None
        if self.speech_duration_ms >= self.min_speech_ms:
            segment = np.concatenate(self.audio_buffer)
            logger.debug(f"Flushed VAD buffer. Segment duration: {self.speech_duration_ms:.1f}ms")
        
        self._reset_state()
        return segment

    def _reset_state(self):
        """Resets the internal tracking state and buffer."""
        self.is_speaking = False
        self.audio_buffer = []
        self.silence_duration_ms = 0
        self.speech_duration_ms = 0
