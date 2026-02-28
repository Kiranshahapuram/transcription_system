import logging
from datetime import datetime
from typing import List, Dict

from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from sqlalchemy import select

from database.db import SessionLocal
from database.models import Session, Transcript, Alert

logger = logging.getLogger(__name__)

class SessionExporter:
    """
    Exports a completed transcription session to a professional DOCX document.
    Queries PostgreSQL directly for metadata, transcripts, and alerts.
    """

    # Distinct colors for speakers to make the transcript readable
    SPEAKER_COLORS = [
        RGBColor(0x00, 0x00, 0xFF), # Blue
        RGBColor(0xFF, 0x00, 0x00), # Red
        RGBColor(0x00, 0x80, 0x00), # Green
        RGBColor(0x80, 0x00, 0x80), # Purple
        RGBColor(0xFF, 0xA5, 0x00), # Orange
        RGBColor(0x00, 0x80, 0x80), # Teal
        RGBColor(0x80, 0x80, 0x00), # Olive
    ]

    def __init__(self):
        self._speaker_color_map: Dict[str, RGBColor] = {}
        self._color_index = 0

    def _get_speaker_color(self, speaker_label: str) -> RGBColor:
        """Assigns a consistent color to each speaker label."""
        if speaker_label not in self._speaker_color_map:
            color = self.SPEAKER_COLORS[self._color_index % len(self.SPEAKER_COLORS)]
            self._speaker_color_map[speaker_label] = color
            self._color_index += 1
        return self._speaker_color_map[speaker_label]

    def export(self, session_id: int, output_path: str) -> None:
        """
        Fetches session data from DB and generates a DOCX report.
        """
        db = SessionLocal()
        try:
            # 1. Query Metadata
            session = db.query(Session).filter(Session.id == session_id).one_or_none()
            if not session:
                logger.error(f"Cannot export: Session {session_id} not found.")
                return

            # 2. Query Transcripts
            transcripts = db.query(Transcript)\
                .filter(Transcript.session_id == session_id)\
                .order_by(Transcript.spoken_at.asc())\
                .all()

            # 3. Query Alerts
            alerts = db.query(Alert)\
                .filter(Alert.session_id == session_id)\
                .order_by(Alert.spoken_at.asc())\
                .all()

            # 4. Create Document
            doc = Document()

            # Title Section
            title = doc.add_heading(f"Session Transcript: {session.name}", 0)
            title.alignment = WD_ALIGN_PARAGRAPH.CENTER

            # Metadata Section
            started = session.started_at.strftime("%Y-%m-%d %H:%M:%S")
            ended = session.ended_at.strftime("%Y-%m-%d %H:%M:%S") if session.ended_at else "Ongoing"
            
            duration_str = "N/A"
            if session.ended_at:
                duration = session.ended_at - session.started_at
                duration_str = str(duration).split('.')[0] # Remove microseconds

            metadata = doc.add_paragraph()
            metadata.add_run(f"Started: ").bold = True
            metadata.add_run(f"{started}\n")
            metadata.add_run(f"Ended: ").bold = True
            metadata.add_run(f"{ended}\n")
            metadata.add_run(f"Duration: ").bold = True
            metadata.add_run(f"{duration_str}\n")
            metadata.add_run(f"Speakers: ").bold = True
            metadata.add_run(f"{session.total_speakers}\n")
            metadata.add_run(f"Alerts Triggered: ").bold = True
            metadata.add_run(f"{len(alerts)}")

            doc.add_paragraph() # Spacer

            # Full Transcript Section
            doc.add_heading("Full Transcript", level=1)
            
            for entry in transcripts:
                p = doc.add_paragraph(style='No Spacing')
                
                # Timestamp
                timestamp = entry.spoken_at.strftime("[%H:%M:%S]")
                p.add_run(f"{timestamp}  ")
                
                # Speaker (Bold + Color)
                speaker_run = p.add_run(f"{entry.speaker_label}:  ")
                speaker_run.bold = True
                speaker_run.font.color.rgb = self._get_speaker_color(entry.speaker_label)
                
                # Text
                p.add_run(entry.text)

            # Page Break
            doc.add_page_break()

            # Keyword Alerts Section
            doc.add_heading("Keyword Alerts Summary", level=1)

            if not alerts:
                doc.add_paragraph("No alerts triggered during this session.")
            else:
                for alert in alerts:
                    p = doc.add_paragraph(style='List Bullet')
                    
                    # Timestamp
                    ts = alert.spoken_at.strftime("[%H:%M:%S]")
                    p.add_run(f"{ts}  ")
                    
                    # Keyword (Uppercase + Bold)
                    kw_run = p.add_run(f"KEYWORD: {alert.keyword.upper()}  ")
                    kw_run.bold = True
                    
                    # Score
                    p.add_run(f"(Score: {alert.match_score}%)\n")
                    
                    # Context (italicized, limit to 200 chars as requested)
                    context = alert.matched_text[:200] if alert.matched_text else "N/A"
                    context_run = p.add_run(f"Context: \"{context}...\"")
                    context_run.italic = True

            # 5. Save
            doc.save(output_path)
            logger.info(f"Successfully exported session {session_id} to {output_path}")

        except Exception as e:
            logger.error(f"Failed to export session {session_id}: {e}")
            raise
        finally:
            db.close()
