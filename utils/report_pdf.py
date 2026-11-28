"""Minimal PDF builder for shift/session reports (no external deps)."""
from __future__ import annotations

from datetime import datetime
from typing import List


def _esc(s: str) -> str:
    return (
        str(s)
        .replace("\\", "\\\\")
        .replace("(", "\\(")
        .replace(")", "\\)")
    )


def build_session_pdf(lines: List[str], title: str = "AI Vision Shift Report") -> bytes:
    """Build a simple single-page-per-chunk PDF from plain text lines."""
    # Paginate ~45 lines per page
    pages: List[List[str]] = []
    chunk: List[str] = []
    for ln in lines:
        chunk.append(ln[:110])
        if len(chunk) >= 45:
            pages.append(chunk)
            chunk = []
    if chunk:
        pages.append(chunk)
    if not pages:
        pages = [["(empty report)"]]

    objects: List[bytes] = []
    # 1 catalog, 2 pages tree, then per page: page + content

    def add_obj(data: str) -> int:
        objects.append(data.encode("latin-1", errors="replace"))
        return len(objects)

    # We'll assemble after knowing page object ids
    page_content_ids = []
    page_obj_ids = []

    content_objs = []
    for page_lines in pages:
        y = 800
        parts = ["BT", "/F1 10 Tf", "50 800 Td", "12 TL"]
        first = True
        for ln in page_lines:
            text = _esc(ln)
            if first:
                parts.append(f"({text}) Tj")
                first = False
            else:
                parts.append(f"T* ({text}) Tj")
        parts.append("ET")
        stream = "\n".join(parts)
        content_objs.append(stream)

    # Object numbers: 1=catalog 2=pages 3=font, then pairs content/page
    # Build sequentially
    objs: List[str] = []
    objs.append("")  # 1-index

    # Placeholder; fill later
    font_id = 3
    # content streams
    content_ids = []
    for stream in content_objs:
        content_ids.append(None)  # filled after

    # Actually build:
    # 1 Catalog
    # 2 Pages
    # 3 Font
    # 4,5 page1 content, page1
    # 6,7 page2...

    catalog_id = 1
    pages_id = 2
    font_id = 3

    body_objs = {}  # id -> str

    body_objs[font_id] = "<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>"

    page_ids = []
    next_id = 4
    for stream in content_objs:
        cid = next_id
        pid = next_id + 1
        next_id += 2
        body_objs[cid] = f"<< /Length {len(stream.encode('latin-1', errors='replace'))} >>\nstream\n{stream}\nendstream"
        body_objs[pid] = (
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
            f"/Contents {cid} 0 R /Resources << /Font << /F1 {font_id} 0 R >> >> >>"
        )
        page_ids.append(pid)

    kids = " ".join(f"{i} 0 R" for i in page_ids)
    body_objs[pages_id] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>"
    body_objs[catalog_id] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>"

    # Assemble PDF
    out = bytearray()
    out.extend(b"%PDF-1.4\n")
    offsets = {0: 0}
    max_id = max(body_objs.keys())
    for i in range(1, max_id + 1):
        offsets[i] = len(out)
        out.extend(f"{i} 0 obj\n".encode("ascii"))
        out.extend(body_objs[i].encode("latin-1", errors="replace"))
        out.extend(b"\nendobj\n")
    xref_pos = len(out)
    out.extend(f"xref\n0 {max_id + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for i in range(1, max_id + 1):
        out.extend(f"{offsets[i]:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {max_id + 1} /Root {catalog_id} 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return bytes(out)
