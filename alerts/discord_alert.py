import os
import logging
import requests
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

class DiscordAlert:
    """
    Sends keyword detection alerts to a Discord channel via Webhook.
    """

    def __init__(self):
        self.webhook_url = os.getenv("DISCORD_WEBHOOK_URL")
        
        if not self.webhook_url:
            logger.warning("DISCORD_WEBHOOK_URL missing in .env. Discord alerts will be disabled.")
            self.enabled = False
        else:
            self.enabled = True
            logger.info("DiscordAlert initialized and enabled.")

    def send(self, match: dict, speaker: str, transcript: str) -> None:
        """
        Sends a message to Discord webhook.
        
        Args:
            match: Dict from KeywordMatcher containing 'keyword', 'score', and 'text'.
            speaker: The speaker label.
            transcript: The full transcript context.
        """
        if not self.enabled:
            return

        keyword = match.get('keyword', 'UNKNOWN').upper()
        score = match.get('score', 0)
        
        content = (
            f"🔔 **KEYWORD ALERT** 🔔\n"
            f"**Keyword:** {keyword} ({score}%)\n"
            f"**Speaker:** {speaker}\n"
            f"**Context:** \"{transcript[:200]}...\""
        )

        payload = {"content": content}

        try:
            response = requests.post(self.webhook_url, json=payload, timeout=5)
            response.raise_for_status()
            logger.info(f"Discord alert sent for keyword: {keyword}")
        except Exception as e:
            logger.error(f"Failed to send Discord alert: {e}")
            pass
