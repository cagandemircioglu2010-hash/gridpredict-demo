"""Build a clean source ZIP for the submission portal.

Allow-list based: only code, docs, small outputs, the sample meter file and
submission files go in. Never included: virtual environments, caches, the raw
dataset, uploaded meter data, credentials.

Before zipping, :func:`check_pdfs` refuses to package a deck whose PDF is
missing or was rendered from an older PPTX or older results. Everyday
development (``run``, ``slides`` without LibreOffice) is not affected.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

from . import config

INCLUDE_FILES = ["README.md", "requirements.txt", "requirements-dev.txt", "pyproject.toml", "Makefile", "app.py",
                 ".gitignore", ".streamlit/config.toml", ".github/workflows/tests.yml"]
INCLUDE_DIRS = {"gridpredict": {".py"}, "tests": {".py"}, "docs": {".md"}, "samples": {".csv", ".md"},
                "tools": {".py", ".md", ".txt"},
                "outputs": {".json", ".csv", ".md", ".png"},
                "submission": {".md", ".pptx", ".pdf", ".json", ".html"}}
NEVER = {".venv", "__pycache__", ".pytest_cache", "data", "dist", ".DS_Store", ".env", "uploads", "work",
         "TESLIM_KONTROL_LISTESI.md"}   # the submission checklist is for the team, not the jury
REQUIRED_DECKS = ("GridPredict_sunum.pptx", "GridPredict_ek_slaytlar.pptx")


class StalePDFError(RuntimeError):
    pass


def check_pdfs() -> list[str]:
    """Return a list of problems with the required PDFs (empty when all are current)."""
    from .data import sha256_of
    from .report import outputs_fingerprint
    from .slides import read_manifest

    manifest, problems = read_manifest(), []
    current_outputs = outputs_fingerprint()
    for deck in REQUIRED_DECKS:
        pptx = config.SUBMISSION_DIR / deck
        pdf = pptx.with_suffix(".pdf")
        entry = manifest.get(deck)
        if not pptx.exists():
            problems.append(f"{deck} yok")
        elif not pdf.exists():
            problems.append(f"{pdf.name} yok")
        elif not entry or not entry.get("pdf_sha256"):
            problems.append(f"{pdf.name} için kayıt yok (PDF bu PPTX'ten üretilmemiş olabilir)")
        elif entry["pptx_sha256"] != sha256_of(pptx):
            problems.append(f"{pdf.name} eski: {deck} PDF'ten sonra yeniden yazılmış")
        elif entry["pdf_sha256"] != sha256_of(pdf):
            problems.append(f"{pdf.name} kayıttan sonra değişmiş")
        elif entry["outputs_sha256"] != current_outputs:
            problems.append(f"{pdf.name} eski: sonuç dosyaları slaytlar üretildikten sonra değişmiş")
    return problems


def build_zip(out: Path | None = None) -> Path:
    problems = check_pdfs()
    if problems:
        raise StalePDFError("Teslim paketi oluşturulmadı; PDF'ler güncel değil:\n  - " + "\n  - ".join(problems)
                            + "\nÇözüm: LibreOffice kurulu iken `.venv/bin/python -m gridpredict slides` çalıştırın.")
    out = out or config.ROOT / "dist" / "GridPredict_kaynak.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    files = [config.ROOT / f for f in INCLUDE_FILES if (config.ROOT / f).exists()]
    for folder, suffixes in INCLUDE_DIRS.items():
        files += sorted(p for p in (config.ROOT / folder).rglob("*")
                        if p.is_file() and p.suffix in suffixes
                        and not NEVER.intersection(p.relative_to(config.ROOT).parts))
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.write(f, Path("GridPredict") / f.relative_to(config.ROOT))
        zf.writestr("GridPredict/data/raw/README.txt",
                    "Ham veri bu ZIP'e eklenmedi; demo icin gerekmez (outputs/ klasorundeki hazir sonuclari okur).\n"
                    "Deneyi bastan uretmek icin proje klasorunde:\n"
                    "    .venv/bin/python -m gridpredict download\n"
                    f"Kaynak: {config.DATA_URLS[0]}\n"
                    f"Beklenen SHA-256: {config.EXPECTED_SHA256}\n")
    size_mb = out.stat().st_size / 1e6
    print(f"[gridpredict] {len(files)} files -> {out.relative_to(config.ROOT)} ({size_mb:.1f} MB)")
    return out
