import os
import logging
import requests
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

class TelegramAlert:
    """
    Sends keyword detection alerts to a Telegram chat via Bot API.
    """

    def __init__(self):
        self.bot_token = os.getenv("TELEGRAM_BOT_TOKEN")
        self.chat_id = os.getenv("TELEGRAM_CHAT_ID")
        
        if not self.bot_token or not self.chat_id:
            logger.warning("TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID missing in .env. Telegram alerts will be disabled.")
            self.enabled = False
        else:
            self.enabled = True
            logger.info("TelegramAlert initialized and enabled.")

    def send(self, match: dict, speaker: str, transcript: str) -> None:
        """
        Sends a rich alert message to Telegram.
        
        Args:
            match: Dict from KeywordMatcher containing 'keyword', 'score', and 'text'.
            speaker: The speaker label (e.g., 'SPEAKER_00').
            transcript: The full transcript context.
        """
        if not self.enabled:
            return

        timestamp = datetime.now().strftime("%H:%M:%S")
        keyword = match.get('keyword', 'UNKNOWN').upper()
        score = match.get('score', 0)
        
        # Format rich message
        # Use HTML parsing for bold/italic support in Telegram
        message = (
            f"🚨 <b>KEYWORD ALERT</b> 🚨\n\n"
            f"<b>Time:</b> [{timestamp}]\n"
            f"<b>Keyword:</b> {keyword}\n"
            f"<b>Match Score:</b> {score}%\n"
            f"<b>Speaker:</b> {speaker}\n\n"
            f"<i>Context:</i> \"{transcript[:200]}...\""
        )

        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        payload = {
            "chat_id": self.chat_id,
            "text": message,
            "parse_mode": "HTML"
        }

        try:
            response = requests.post(url, json=payload, timeout=5)
            response.raise_for_status()
            logger.info(f"Telegram alert sent for keyword: {keyword}")
        except Exception as e:
            logger.error(f"Failed to send Telegram alert: {e}")
            # Ensure a failed alert never crashes the pipeline
            pass
