import queue
import time
import logging
from typing import Generator
import pyaudio
import numpy as np

from config import SAMPLE_RATE, CHUNK_SIZE

logger = logging.getLogger(__name__)

class LiveAudioCapture:
    """
    Captures live audio from the microphone using PyAudio.
    Yields chunks of audio strictly adhering to the project standards:
    - 16,000 Hz sample rate
    - Mono (1 channel)
    - float32 format normalized to [-1.0, 1.0]
    - 512 samples per chunk
    """
    def __init__(self, sample_rate: int = SAMPLE_RATE, chunk_size: int = CHUNK_SIZE):
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.format = pyaudio.paFloat32
        self.channels = 1
        
        self.p = pyaudio.PyAudio()
        self.stream = None
        self.audio_queue = queue.Queue()
        self.is_running = False

    def _callback(self, in_data, frame_count, time_info, status):
        """PyAudio callback to put audio chunks into a queue asynchronously."""
        if self.is_running:
            # We receive paFloat32 directly, but it comes as raw bytes
            audio_data = np.frombuffer(in_data, dtype=np.float32)
            self.audio_queue.put(audio_data)
        return (None, pyaudio.paContinue)

    def start(self):
        """Starts the audio capture stream."""
        if self.stream is not None:
            logger.warning("Stream is already running.")
            return

        self.is_running = True
        try:
            # Note: Depending on OS/drivers, default input device might not support exactly 16kHz.
            # PyAudio might require resampling in extremely rare cases, but most modern OSs 
            # allow requesting 16kHz directly and resample at the OS level.
            self.stream = self.p.open(
                format=self.format,
                channels=self.channels,
                rate=self.sample_rate,
                input=True,
                frames_per_buffer=self.chunk_size,
                stream_callback=self._callback
            )
            self.stream.start_stream()
            logger.info(f"Live audio capture started (Rate: {self.sample_rate}Hz, Chunk: {self.chunk_size})")
        except Exception as e:
            self.is_running = False
            logger.error(f"Failed to start audio stream: {e}")
            raise

    def get_chunk(self) -> np.ndarray:
        """
        Returns a single normalized float32 numpy array of shape (chunk_size,).
        Blocks for up to 0.1 seconds. Returns None if no chunk is available.
        """
        if not self.is_running:
            return None
        try:
            return self.audio_queue.get(timeout=0.1)
        except queue.Empty:
            return None

    def get_chunks(self) -> Generator[np.ndarray, None, None]:
        """
        Yields normalized float32 numpy arrays of shape (chunk_size,).
        Generator wrapper around get_chunk().
        """
        while self.is_running:
            chunk = self.get_chunk()
            if chunk is not None:
                yield chunk
            else:
                continue

    def stop(self):
        """Stops the audio stream and terminates PyAudio."""
        self.is_running = False
        if self.stream is not None:
            self.stream.stop_stream()
            self.stream.close()
            self.stream = None
        self.p.terminate()
        logger.info("Live audio capture stopped.")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
