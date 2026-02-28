"""
SQLAlchemy ORM models defining the database schema for the transcription system.
"""

from datetime import datetime
from typing import Optional

from sqlalchemy import String, Text, Integer, Float, DateTime, ForeignKey, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

class Base(DeclarativeBase):
    """Base class for all SQLAlchemy declarative models."""
    pass

class Session(Base):
    """
    Records an individual transcription session (either live mic or file).
    Matches the Phase 2 schema requirements.
    """
    __tablename__ = 'sessions'

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    ended_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    source_type: Mapped[str] = mapped_column(String(20)) # Expected: 'live' or 'file'
    source_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    total_speakers: Mapped[int] = mapped_column(Integer, default=0)

    # Relationships are useful for cascading deletes or querying full session history
    transcripts: Mapped[list["Transcript"]] = relationship(back_populates="session", cascade="all, delete-orphan")
    alerts: Mapped[list["Alert"]] = relationship(back_populates="session", cascade="all, delete-orphan")


class Transcript(Base):
    """
    Records individual diarized and transcribed speech segments.
    """
    __tablename__ = 'transcripts'

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(ForeignKey('sessions.id'), nullable=False)
    speaker_label: Mapped[str] = mapped_column(String(50), default='UNKNOWN')
    text: Mapped[str] = mapped_column(Text, nullable=False)
    spoken_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    duration_ms: Mapped[int] = mapped_column(Integer, default=0)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)

    session: Mapped["Session"] = relationship(back_populates="transcripts")
    alerts: Mapped[list["Alert"]] = relationship(back_populates="transcript", cascade="all, delete-orphan")


class Alert(Base):
    """
    Records a detected keyword from a transcript segment.
    """
    __tablename__ = 'alerts'

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(ForeignKey('sessions.id'), nullable=False)
    transcript_id: Mapped[int] = mapped_column(ForeignKey('transcripts.id'), nullable=False)
    keyword: Mapped[str] = mapped_column(String(255), nullable=False)
    match_score: Mapped[int] = mapped_column(Integer, default=0)
    matched_text: Mapped[Optional[str]] = mapped_column(Text)
    spoken_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    alert_channel: Mapped[str] = mapped_column(String(50), default='telegram')

    session: Mapped["Session"] = relationship(back_populates="alerts")
    transcript: Mapped["Transcript"] = relationship(back_populates="alerts")
