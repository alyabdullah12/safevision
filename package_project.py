"""
package_project.py — Creates a clean, standalone ZIP distribution of the complete SafeVision system.
"""

from __future__ import annotations

import os
import sys
import zipfile
from pathlib import Path

def create_project_zip(project_dir: Path, output_zip_path: Path):
    print(f"Creating complete project distribution ZIP: {output_zip_path.name}")
    print(f"Source: {project_dir.resolve()}")

    exclude_dirs = {"venv", "__pycache__", ".pytest_cache", ".git", "runs", ".cache"}
    exclude_exts = {".pyc", ".tmp"}

    file_count = 0
    total_bytes = 0

    with zipfile.ZipFile(output_zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(project_dir):
            # Modify dirs in-place to skip excluded directories
            dirs[:] = [d for d in dirs if d not in exclude_dirs and not d.startswith(".")]

            for file in files:
                if any(file.endswith(ext) for ext in exclude_exts):
                    continue

                full_path = Path(root) / file
                rel_path = full_path.relative_to(project_dir)

                # Avoid zipping the zip itself
                if full_path.resolve() == output_zip_path.resolve():
                    continue

                zipf.write(full_path, arcname=str(rel_path))
                file_count += 1
                total_bytes += full_path.stat().st_size

    mb_size = output_zip_path.stat().st_size / (1024 * 1024)
    print(f"\n[SUCCESS] Packaged {file_count} files ({mb_size:.2f} MB compressed) into: {output_zip_path}")

if __name__ == "__main__":
    proj_dir = Path(__file__).parent.resolve()
    target_zip = proj_dir.parent / "SafeVision_ResearchGrade_System.zip"
    create_project_zip(proj_dir, target_zip)
