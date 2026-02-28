import time
import logging
from typing import List, Dict

from rapidfuzz import fuzz
from config import (
    KEYWORDS,
    FUZZY_THRESHOLD,
    MIN_KEYWORD_LENGTH,
    ALERT_COOLDOWN_SECONDS
)

logger = logging.getLogger(__name__)

class KeywordMatcher:
    """
    Detects keywords in transcription text using fuzzy matching and exact matching.
    
    Features:
    - Fuzzy matching (partial_ratio) for keywords >= 5 characters.
    - Exact matching for keywords < 5 characters (prevents false positives).
    - Per-keyword cooldown mechanism to prevent duplicate alerts.
    - Match scores returned to help with alert severity if needed.
    """
    
    def __init__(self):
        # Store last alert timestamp for each keyword to handle cooldowns
        self.last_alert_times: Dict[str, float] = {}
        
        # Log active keywords for transparency
        logger.info(f"KeywordMatcher initialized with {len(KEYWORDS)} keywords.")
        logger.debug(f"Active keywords: {KEYWORDS}")

    def check(self, text: str) -> List[dict]:
        """
        Scans normalized text for defined keywords.
        
        Args:
            text: The original transcript text to scan.
            
        Returns:
            List of dicts, each containing:
            - 'keyword': str (matched keyword as defined in config)
            - 'score': int (matching score, 0-100)
            - 'text': str (the original transcript text context)
        """
        if not text:
            return []

        # Normalize text for matching
        normalized_text = text.lower().strip()
        matches = []
        now = time.time()

        for keyword in KEYWORDS:
            kw_lower = keyword.lower()
            kw_len = len(kw_lower)
            
            # 1. Cooldown Check: Skip if this keyword alerted recently
            last_hit = self.last_alert_times.get(kw_lower, 0)
            if now - last_hit < ALERT_COOLDOWN_SECONDS:
                continue

            score = 0
            
            # 2. Matching Logic
            if kw_len < MIN_KEYWORD_LENGTH:
                # Exact match only for short words
                if kw_lower in normalized_text:
                    score = 100
            else:
                # Fuzzy partial ratio matching for longer words
                # We use partial_ratio so "quorum" matches in "we have quorum today"
                score = fuzz.partial_ratio(kw_lower, normalized_text)
            
            # 3. Check if we hit the threshold
            if score >= FUZZY_THRESHOLD:
                # Update cooldown and record match
                self.last_alert_times[kw_lower] = now
                
                logger.info(f"Keyword MATCH: '{keyword}' (score: {score}) in '{text[:50]}...'")
                
                matches.append({
                    "keyword": keyword,
                    "score": int(score),
                    "text": text
                })

        return matches
