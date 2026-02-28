"""
Configuration settings for the Real-Time Video Transcription and Keyword Alert System.
All modules should import these defaults to avoid scattered magic numbers.
"""

from typing import List

# Keywords to match in the transcription
KEYWORDS: List[str] = [
    'motion to adjourn', 'point of order', 'call to vote',
    'amendment', 'quorum', 'filibuster', 'second the motion',
    'objection', 'unanimous consent', 'roll call',
]

# Fuzzy matching threshold for RapidFuzz (out of 100)
# ASR engines produce small errors. Fuzzy matching catches near-misses like "qurom" -> "quorum".
FUZZY_THRESHOLD: int = 75

# Minimum length of a keyword to be considered
MIN_KEYWORD_LENGTH: int = 5

# Cooldown time in seconds to prevent duplicate alerts for the same keyword
ALERT_COOLDOWN_SECONDS: int = 10

# Whisper model configuration
# "small" is the best balance of accuracy and CPU latency.
WHISPER_MODEL: str = 'small'
WHISPER_DEVICE: str = 'auto' # "auto" will select CUDA/GPU if available, otherwise CPU

# Silero VAD (Voice Activity Detection) configuration
# Threshold of 0.5 for separating speech from background noise
VAD_THRESHOLD: float = 0.5

# Minimum speech duration in milliseconds
MIN_SPEECH_MS: int = 300

# Audio standard parameters
# Required by Silero VAD and Whisper models
SAMPLE_RATE: int = 16000

# Chunk size for incoming audio stream (required by Silero VAD)
# ~32ms of audio per chunk at 16kHz
CHUNK_SIZE: int = 512
