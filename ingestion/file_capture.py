import logging
import subprocess
from typing import Generator
import numpy as np
import os

from config import SAMPLE_RATE, CHUNK_SIZE

logger = logging.getLogger(__name__)

class FileAudioCapture:
    """
    Captures audio from an existing video or audio file using FFmpeg.
    Yields chunks of audio strictly adhering to the project standards:
    - 16,000 Hz sample rate
    - Mono (1 channel)
    - float32 format normalized to [-1.0, 1.0]
    - 512 samples per chunk
    """
    def __init__(self, file_path: str, sample_rate: int = SAMPLE_RATE, chunk_size: int = CHUNK_SIZE):
        self.file_path = file_path
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.process = None

        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"Source file not found: {self.file_path}")

    def start(self):
        """Starts the FFmpeg subprocess to decode audio and output raw bytes."""
        if self.process is not None:
            logger.warning("FFmpeg process is already running.")
            return

        # FFmpeg command to decode audio, resample to 16kHz mono, and output as raw 32-bit float (little-endian)
        cmd = [
            'ffmpeg',
            '-i', self.file_path,
            '-f', 'f32le',           # Raw 32-bit float, little-endian
            '-ac', '1',              # 1 channel (mono)
            '-ar', str(self.sample_rate), # 16000 Hz
            '-loglevel', 'quiet',    # Suppress verbose ffmpeg output
            '-'                      # Output to stdout
        ]

        logger.info(f"Starting file capture from {self.file_path} (Rate: {self.sample_rate}Hz, Chunk: {self.chunk_size})")
        try:
            self.process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )
        except Exception as e:
            logger.error(f"Failed to start FFmpeg subprocess: {e}")
            raise RuntimeError(f"Ensure ffmpeg is installed and on your PATH. Error: {e}")

    def get_chunk(self) -> np.ndarray:
        """
        Reads and returns a single normalized float32 numpy array of shape (chunk_size,).
        Returns None if EOF is reached or process is not running.
        """
        if self.process is None:
            return None

        # 4 bytes per float32
        bytes_per_chunk = self.chunk_size * 4
        
        try:
            raw_bytes = self.process.stdout.read(bytes_per_chunk)
            if not raw_bytes:
                return None
            
            audio_chunk = np.frombuffer(raw_bytes, dtype=np.float32)
            
            if len(audio_chunk) < self.chunk_size:
                # Pad the last chunk with zeros if it's too short
                padding = np.zeros(self.chunk_size - len(audio_chunk), dtype=np.float32)
                audio_chunk = np.concatenate([audio_chunk, padding])
                
            return audio_chunk
        except Exception as e:
            logger.error(f"Error reading from FFmpeg: {e}")
            return None

    def get_chunks(self) -> Generator[np.ndarray, None, None]:
        """
        Yields normalized float32 numpy arrays of shape (chunk_size,).
        Generator wrapper around get_chunk().
        """
        while True:
            chunk = self.get_chunk()
            if chunk is None:
                break
            yield chunk

        logger.info("Finished reading all audio chunks from file.")

    def stop(self):
        """Stops the FFmpeg subprocess."""
        if self.process is not None:
            self.process.terminate()
            self.process.wait()
            self.process = None
            logger.info("File audio capture stopped.")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
