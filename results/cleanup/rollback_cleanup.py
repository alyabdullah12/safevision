"""
rollback_cleanup.py — Restores all quarantined files from cleanup_quarantine/ back to their original paths.
Usage:
    .\venv\Scripts\python.exe results\cleanup\rollback_cleanup.py
"""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
MANIFEST = ROOT / "results" / "cleanup" / "cleanup_manifest.json"

def rollback():
    if not MANIFEST.exists():
        print(f"Manifest not found: {MANIFEST}")
        return
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    restored = 0
    for item in data.get("quarantined_files", []):
        q_path = ROOT / item["quarantine_path"]
        orig_path = ROOT / item["path"]
        if q_path.exists():
            orig_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(q_path), str(orig_path))
            restored += 1
    print(f"Restored {restored} files from cleanup_quarantine/ to their original locations.")

if __name__ == "__main__":
    rollback()
