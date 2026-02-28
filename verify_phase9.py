import os
import sys
import logging
from dotenv import load_dotenv

# Import components to verify they are correctly implemented
try:
    from database.db import init_db, create_session, SessionLocal
    from database.models import Session
    from alerts.telegram_alert import TelegramAlert
    from alerts.discord_alert import DiscordAlert
    from main import main as main_func
    logger_ok = True
except ImportError as e:
    print(f"❌ IMPORT ERROR: {e}")
    sys.exit(1)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def verify_phase9():
    """Verify Phase 9: Environment, database, and integration readiness."""
    load_dotenv()
    
    # 1. Check .env variables
    required_vars = [
        "TELEGRAM_BOT_TOKEN", 
        "TELEGRAM_CHAT_ID", 
        "DISCORD_WEBHOOK_URL", 
        "DATABASE_URL", 
        "HF_TOKEN"
    ]
    
    missing = []
    for var in required_vars:
        val = os.getenv(var)
        if not val or val == "your_token_here":
            missing.append(var)
    
    if missing:
        logger.warning(f"⚠️ Missing or placeholder .env variables: {', '.join(missing)}")
        logger.warning("Alerts may be disabled, but the core pipeline will still run.")
    else:
        logger.info("✅ All required .env variables are present.")

    # 2. Verify Database Connection
    logger.info("Testing database connection...")
    try:
        init_db()
        # Test creation/deletion
        sid = create_session("VERIFY_PHASE_9_TEST", "live")
        db = SessionLocal()
        s = db.query(Session).filter(Session.id == sid).first()
        if s:
            db.delete(s)
            db.commit()
            logger.info("✅ Database connection and CRUD verified.")
        else:
            raise Exception("Session record was not found after creation.")
        db.close()
    except Exception as e:
        logger.error(f"❌ DATABASE ERROR: {e}")
        sys.exit(1)

    # 3. Verify Alert Modules
    logger.info("Verifying alert modules...")
    tg = TelegramAlert()
    ds = DiscordAlert()
    # Just check if they initialized (enabled/disabled based on env)
    logger.info(f"Telegram alerts enabled: {tg.enabled}")
    logger.info(f"Discord alerts enabled: {ds.enabled}")
    
    logger.info("✅ Phase 9 checks complete. The system is ready for full integration testing.")

if __name__ == "__main__":
    print("=" * 40)
    print(" Phase 9 Verification Script")
    print("=" * 40)
    verify_phase9()
    print("\n✅ SYSTEM READY. Run 'python main.py live' to start the application.")
