"""Batch scans into one PDF; searchable (OCR text layer) when Tesseract is installed."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image


def tesseract_available() -> bool:
    return shutil.which("tesseract") is not None


def images_to_pdf(image_paths, out_pdf, searchable=True, lang="eng", dpi=200) -> str:
    """Write all images into `out_pdf`. Returns 'searchable' or 'image-only'."""
    image_paths = [str(p) for p in image_paths]
    if not image_paths:
        raise ValueError("no images to write")
    out_pdf = Path(out_pdf)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    if searchable and tesseract_available():
        with tempfile.TemporaryDirectory() as td:
            lst = Path(td) / "pages.txt"
            lst.write_text("\n".join(os.path.abspath(p) for p in image_paths) + "\n")
            base = out_pdf.with_suffix("")
            cmd = ["tesseract", str(lst), str(base), "-l", lang, "--dpi", str(dpi), "pdf"]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0 and out_pdf.exists():
                return "searchable"
            print(f"[pdf] tesseract failed ({r.stderr.strip()[:200]}); writing image-only PDF")

    pages = [Image.open(p).convert("RGB") for p in image_paths]
    pages[0].save(out_pdf, save_all=True, append_images=pages[1:], resolution=dpi)
    return "image-only"
