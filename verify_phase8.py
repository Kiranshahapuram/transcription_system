import os
import logging
import sys
from docx import Document

from database.db import create_session, save_transcript, save_alert, close_session, SessionLocal
from database.models import Session, Transcript, Alert
from export.session_exporter import SessionExporter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

def verify_phase8():
    """Verify the SessionExporter module with dummy data."""
    output_path = "test_transcript.docx"
    session_id = None
    
    try:
        # 1. Insert Dummy Data
        logger.info("Inserting dummy session data...")
        session_id = create_session("Phase 8 Test Session", "file", "test_video.mp4")
        
        # 5 transcripts across 2 speakers
        t1_id = save_transcript(session_id, "SPEAKER_00", "Hello everyone, welcome to the meeting.", 2000, 0.95)
        t2_id = save_transcript(session_id, "SPEAKER_01", "Thank you. Do we have a quorum?", 1500, 0.98)
        t3_id = save_transcript(session_id, "SPEAKER_00", "Yes, we reached quorum five minutes ago.", 2500, 0.92)
        t4_id = save_transcript(session_id, "SPEAKER_01", "Great. I move to call to vote on the amendment.", 3000, 0.96)
        t5_id = save_transcript(session_id, "SPEAKER_00", "Second the motion.", 1000, 0.99)
        
        # 2 alerts
        save_alert(session_id, t2_id, "quorum", 100, "Do we have a quorum?")
        save_alert(session_id, t4_id, "call to vote", 100, "Great. I move to call to vote on the amendment.")
        
        # Close session (updates speaker count and ended_at)
        close_session(session_id)
        
        # 2. Call Export
        logger.info(f"Exporting session {session_id} to {output_path}...")
        exporter = SessionExporter()
        exporter.export(session_id, output_path)
        
        # 3. Verify File
        assert os.path.exists(output_path), "Export file was not created."
        logger.info("✅ Export file exists.")
        
        # 4. Verify Content Structure
        doc = Document(output_path)
        full_text = "\n".join([p.text for p in doc.paragraphs])
        
        assert "Phase 8 Test Session" in full_text, "Session name missing from document."
        assert "Full Transcript" in full_text, "Transcript section missing."
        assert "Keyword Alerts Summary" in full_text, "Alerts section missing."
        
        # Check transcript lines (5 lines expected + 1 fallback UNKNOWN if any)
        # We look for speaker labels
        assert "SPEAKER_00:" in full_text
        assert "SPEAKER_01:" in full_text
        
        # Check alerts
        assert "KEYWORD: QUORUM" in full_text
        assert "KEYWORD: CALL TO VOTE" in full_text
        
        logger.info("✅ Document structure verified.")

    except Exception as e:
        logger.error(f"Verification FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
        
    finally:
        # 5. Cleanup
        logger.info("Cleaning up dummy data and files...")
        if os.path.exists(output_path):
            os.remove(output_path)
            
        if session_id:
            db = SessionLocal()
            try:
                # Cascade delete should handle transcripts and alerts
                sess = db.query(Session).filter(Session.id == session_id).first()
                if sess:
                    db.delete(sess)
                    db.commit()
                logger.info("✅ Database records cleaned up.")
            except Exception as e:
                logger.warning(f"Could not clean up DB records: {e}")
            finally:
                db.close()

if __name__ == "__main__":
    print("=" * 40)
    print(" Phase 8 Verification Script")
    print("=" * 40)
    verify_phase8()
    print("\n✅ ALL CHECKS PASSED. You are ready for Phase 9.")
