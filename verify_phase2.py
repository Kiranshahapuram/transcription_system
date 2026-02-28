"""
Phase 2 Verification Script

This script verifies Phase 2:
1. Connects to PostgreSQL and initializes the schema (tables).
2. Performs basic CRUD operations matching the pipeline flow.
3. Retrieves data to ensure relationships and insertions worked.
"""

import sys
import os
import time

def main():
    # Insert current directory into path
    sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
    
    print("=" * 40)
    print(" Phase 2 Verification Script")
    print("=" * 40)
    
    print("[*] Importing database modules...")
    try:
        from database.db import init_db, create_session, save_transcript, save_alert, close_session, SessionLocal
        from database.models import Session, Transcript, Alert
        print("[+] Modules imported successfully.")
    except ImportError as e:
        print(f"[-] FAIL: Failed to import database modules: {e}")
        return

    print("[*] Attempting to connect to the database and map schema...")
    try:
        init_db()
        print("[+] Schema initialized successfully.")
    except Exception as e:
        print(f"[-] FAIL: Database initialization failed. Is PostgreSQL running on Docker? Error: {e}")
        print("[!] Please run `docker-compose up -d db` and make sure it is ready before running this script.")
        sys.exit(1)

    print("[*] Testing CRUD operations mapping to the pipeline flow...")
    try:
        # 1. Pipeline step: create session
        session_id = create_session(
            name="Test Verification Session",
            source_type="file",
            source_path="/fake/path/to/video.mp4"
        )
        print(f"  [+] Created session (id: {session_id})")

        # 2. Pipeline step: save transcript (Speaker 00)
        time.sleep(0.1) # Simulate time passing for timestamps
        transcript_1_id = save_transcript(
            session_id=session_id,
            speaker="SPEAKER_00",
            text="I would like to make a motion to adjourn this meeting.",
            duration_ms=3500,
            confidence=0.95
        )
        print(f"  [+] Saved transcript (id: {transcript_1_id}, speaker: SPEAKER_00)")

        # 3. Pipeline step: save matched alert for "motion to adjourn"
        alert_1_id = save_alert(
            session_id=session_id,
            transcript_id=transcript_1_id,
            keyword="motion to adjourn",
            match_score=100,
            matched_text="motion to adjourn"
        )
        print(f"  [+] Saved alert (id: {alert_1_id}, keyword: 'motion to adjourn')")

        # 4. Pipeline step: save transcript (Speaker 01)
        transcript_2_id = save_transcript(
            session_id=session_id,
            speaker="SPEAKER_01",
            text="I second the motion.",
            duration_ms=1500,
            confidence=0.98
        )
        print(f"  [+] Saved transcript (id: {transcript_2_id}, speaker: SPEAKER_01)")

        # 5. Pipeline step: save matched alert for "second the motion"
        alert_2_id = save_alert(
            session_id=session_id,
            transcript_id=transcript_2_id,
            keyword="second the motion",
            match_score=100,
            matched_text="second the motion"
        )
        print(f"  [+] Saved alert (id: {alert_2_id}, keyword: 'second the motion')")

        # 6. Pipeline step: close session
        close_session(session_id)
        print(f"  [+] Closed session {session_id}")
        
    except Exception as e:
        print(f"[-] FAIL: Database operations failed: {e}")
        sys.exit(1)

    print("[*] Retrieving inserted data from PostgreSQL to verify relationships...")
    db = SessionLocal()
    try:
        session = db.query(Session).filter(Session.id == session_id).first()
        
        assert session is not None, "Session not found in DB"
        assert session.ended_at is not None, "Session ended_at was not populated"
        assert session.total_speakers == 2, f"Expected 2 total_speakers, got {session.total_speakers}"
        assert len(session.transcripts) == 2, f"Expected 2 transcripts linked, got {len(session.transcripts)}"
        assert len(session.alerts) == 2, f"Expected 2 alerts linked, got {len(session.alerts)}"
        
        print("[+] Relationships and cascades passed verification.")
        
    except AssertionError as e:
        print(f"[-] FAIL: Data integrity check failed: {e}")
        sys.exit(1)
    finally:
        db.close()

    print("=" * 40)
    print("✅ ALL CHECKS PASSED. You are ready for Phase 3.")

if __name__ == "__main__":
    main()
