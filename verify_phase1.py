"""
Phase 1 Verification Script

This script verifies Phase 1 configuration:
1. .env file existence
2. Check if docker and docker-compose are available
3. Check if all required Python dependencies can be imported
4. Check if config values match Phase 1 requirements
"""

import os
import sys
import subprocess
import importlib

def check_env_file():
    print("[*] Checking for .env / .env.template files...")
    base_dir = os.path.dirname(__file__)
    template_path = os.path.join(base_dir, '.env.template')
    env_path = os.path.join(base_dir, '.env')
    
    if not os.path.exists(template_path):
        print("[-] FAIL: .env.template is missing.")
        return False
    print("[+] .env.template is present.")
    if not os.path.exists(env_path):
        print("[!] WARNING: .env file is missing. You should create one from .env.template, but ignoring for now during phase 1 verification.")
    else:
        print("[+] .env is present.")
    return True

def check_docker():
    print("[*] Checking Docker availability...")
    try:
        subprocess.run(['docker', '--version'], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print("[+] Docker is available.")
    except Exception as e:
        print(f"[-] FAIL: Docker is not available or not in PATH. Error: {e}")
        return False

    try:
        # Some systems use `docker compose`, some use `docker-compose`
        subprocess.run(['docker-compose', '--version'], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print("[+] docker-compose is available.")
    except Exception:
        try:
            subprocess.run(['docker', 'compose', 'version'], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            print("[+] docker compose is available.")
        except Exception as e:
            print(f"[-] FAIL: docker-compose is not available. Error: {e}")
            return False
            
    return True

def check_imports():
    print("[*] Checking Python dependencies...")
    dependencies = [
        'faster_whisper',
        'torch',
        'torchaudio',
        'pyannote.audio',
        'pyaudio',
        'numpy',
        'rapidfuzz',
        'sqlalchemy',
        'psycopg2',
        'alembic',
        'docx', # python-docx
        'dotenv', # python-dotenv
        'requests',
        'ffmpeg', # ffmpeg-python
        'soundfile',
    ]

    missing = []
    for dep in dependencies:
        try:
            importlib.import_module(dep)
            print(f"  [+] {dep} imported successfully.")
        except ImportError:
            print(f"  [-] {dep} is missing.")
            missing.append(dep)
            
    if missing:
        print(f"[-] FAIL: Missing dependencies: {', '.join(missing)}.")
        print("[!] Make sure you have installed requirements via `pip install -r requirements.txt`.")
        return False
        
    print("[+] All core dependencies are installed.")
    return True

def check_config():
    print("[*] Checking config.py parameters...")
    try:
        import config
        assert hasattr(config, 'KEYWORDS'), "KEYWORDS missing"
        assert hasattr(config, 'FUZZY_THRESHOLD'), "FUZZY_THRESHOLD missing"
        assert hasattr(config, 'MIN_KEYWORD_LENGTH'), "MIN_KEYWORD_LENGTH missing"
        assert hasattr(config, 'ALERT_COOLDOWN_SECONDS'), "ALERT_COOLDOWN_SECONDS missing"
        assert hasattr(config, 'WHISPER_MODEL'), "WHISPER_MODEL missing"
        assert hasattr(config, 'WHISPER_DEVICE'), "WHISPER_DEVICE missing"
        assert hasattr(config, 'VAD_THRESHOLD'), "VAD_THRESHOLD missing"
        assert hasattr(config, 'MIN_SPEECH_MS'), "MIN_SPEECH_MS missing"
        assert hasattr(config, 'SAMPLE_RATE'), "SAMPLE_RATE missing"
        assert hasattr(config, 'CHUNK_SIZE'), "CHUNK_SIZE missing"
        
        assert config.SAMPLE_RATE == 16000, "SAMPLE_RATE should be 16000"
        assert config.CHUNK_SIZE == 512, "CHUNK_SIZE should be 512"
        assert config.WHISPER_MODEL == 'small', "WHISPER_MODEL should be 'small'"
        print("[+] config.py contains correctly formatted properties.")
        return True
    except Exception as e:
        print(f"[-] FAIL: config.py check failed. Error: {e}")
        return False

def main():
    # Adding the current directory to sys.path so config.py can be easily imported
    sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
    
    print("=" * 40)
    print(" Phase 1 Verification Script")
    print("=" * 40)
    
    checks = [
        check_env_file(),
        check_docker(),
        check_imports(),
        check_config()
    ]
    
    print("=" * 40)
    if all(checks):
        print("✅ ALL CHECKS PASSED. You are ready for Phase 2.")
    else:
        print("❌ SOME CHECKS FAILED. Please review the output above.")
        
if __name__ == "__main__":
    main()
