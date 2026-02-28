"""
Database connection management and CRUD operations.
Acts as the main database interface for the transcription pipeline.
"""

import os
import logging
from typing import Optional
from datetime import datetime, timezone
from dotenv import load_dotenv

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker, scoped_session
from sqlalchemy.exc import SQLAlchemyError

from database.models import Base, Session, Transcript, Alert

# Load environment variables (from .env)
load_dotenv()

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

# Retrieve database URL and fix driver for SQLAlchemy 2.x psycopg2
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://admin:changeme@localhost:5432/transcription_db")

# Automatically switch to using psycopg2 if scheme is postgres:// or postgresql://
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql+psycopg2://", 1)
elif DATABASE_URL.startswith("postgresql://"):
    DATABASE_URL = DATABASE_URL.replace("postgresql://", "postgresql+psycopg2://", 1)

try:
    # pool_pre_ping automatically recovers from disconnected/stale connections 
    engine = create_engine(DATABASE_URL, pool_pre_ping=True)
    SessionLocal = scoped_session(sessionmaker(autocommit=False, autoflush=False, bind=engine))
except Exception as e:
    logger.error(f"Failed to initialize database engine: {e}")
    raise

def init_db():
    """Create all tables defined in Base.metadata."""
    try:
        # This will safely emit CREATE TABLE statements if tables don't exist
        Base.metadata.create_all(bind=engine)
        logger.info("Database initialized with all tables.")
    except SQLAlchemyError as e:
        logger.error(f"Database initialization failed: {e}")
        raise

def create_session(name: str, source_type: str, source_path: Optional[str] = None) -> int:
    """Creates a new transcription session and returns its ID."""
    db = SessionLocal()
    try:
        new_session = Session(
            name=name,
            source_type=source_type,
            source_path=source_path
        )
        db.add(new_session)
        db.commit()
        db.refresh(new_session)
        logger.info(f"Created new session: {name} with ID {new_session.id}")
        return new_session.id
    except SQLAlchemyError as e:
        db.rollback()
        logger.error(f"Failed to create session: {e}")
        raise
    finally:
        db.close()

def save_transcript(session_id: int, speaker: str, text: str, duration_ms: int, confidence: float) -> int:
    """Saves a transcribed segment and returns its ID."""
    db = SessionLocal()
    try:
        new_tx = Transcript(
            session_id=session_id,
            speaker_label=speaker,
            text=text,
            duration_ms=duration_ms,
            confidence=confidence
        )
        db.add(new_tx)
        db.commit()
        db.refresh(new_tx)
        return new_tx.id
    except SQLAlchemyError as e:
        db.rollback()
        logger.error(f"Failed to save transcript: {e}")
        raise
    finally:
        db.close()

def save_alert(session_id: int, transcript_id: int, keyword: str, match_score: int, matched_text: str, alert_channel: str = 'telegram') -> int:
    """Saves a triggered keyword alert and returns its ID."""
    db = SessionLocal()
    try:
        new_alert = Alert(
            session_id=session_id,
            transcript_id=transcript_id,
            keyword=keyword,
            match_score=match_score,
            matched_text=matched_text,
            alert_channel=alert_channel
        )
        db.add(new_alert)
        db.commit()
        db.refresh(new_alert)
        return new_alert.id
    except SQLAlchemyError as e:
        db.rollback()
        logger.error(f"Failed to save alert: {e}")
        raise
    finally:
        db.close()

def close_session(session_id: int):
    """Marks a session as ended and updates the total_speakers count based on the transcripts."""
    db = SessionLocal()
    try:
        # Get unique speakers count for this session
        stmt = select(Transcript.speaker_label).where(Transcript.session_id == session_id).distinct()
        unique_speakers = len(db.execute(stmt).scalars().all())

        # Update session
        session = db.query(Session).filter(Session.id == session_id).first()
        if session:
            session.ended_at = datetime.now(timezone.utc)
            session.total_speakers = unique_speakers
            db.commit()
            logger.info(f"Closed session {session_id} with {unique_speakers} total speakers")
    except SQLAlchemyError as e:
        db.rollback()
        logger.error(f"Failed to close session: {e}")
        raise
    finally:
        db.close()
