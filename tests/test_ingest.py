"""Unit tests for text and PDF ingestion, quality checks, and chunk metadata."""

from pathlib import Path

from rag.ingest import ingest_document


def _write_minimal_pdf(pdf_path: Path, text: str) -> None:
    """Create a minimal valid 1-page PDF readable by pypdf without extra libraries."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")

    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n",
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        f"5 0 obj << /Length {len(stream)} >> stream\n".encode("latin-1")
        + stream
        + b"\nendstream endobj\n",
    ]

    header = b"%PDF-1.4\n"
    offsets: list[int] = []
    body = bytearray(header)
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)

    xref_pos = len(body)
    body.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    body.extend(b"0000000000 65535 f \n")
    for off in offsets:
        body.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    body.extend(
        f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    pdf_path.write_bytes(bytes(body))


def test_ingest_seed_arabic_and_english_text_files():
    en_path = Path("tests/fixtures/seed_telecom_en.txt")
    ar_path = Path("tests/fixtures/seed_telecom_ar.txt")

    en_chunks, en_reports = ingest_document(en_path)
    ar_chunks, ar_reports = ingest_document(ar_path)

    assert len(en_chunks) >= 2
    assert len(ar_chunks) >= 2
    assert all(r.passed for r in en_reports)
    assert all(r.passed for r in ar_reports)

    assert en_chunks[0].doc_id == "seed_telecom_en"
    assert en_chunks[0].chunk_id == "seed_telecom_en::p1::c1"
    assert en_chunks[0].page == 1
    assert en_chunks[0].language == "en"
    assert len(en_chunks[0].doc_sha256) == 64

    assert ar_chunks[0].doc_id == "seed_telecom_ar"
    assert ar_chunks[0].chunk_id == "seed_telecom_ar::p1::c1"
    assert ar_chunks[0].language == "ar"


def test_ingest_pdf_via_pypdf(tmp_path: Path):
    pdf_file = tmp_path / "sample_pdpl_notice.pdf"
    _write_minimal_pdf(
        pdf_file,
        "PDPL requires explicit lawful basis and data minimization for subscriber records.",
    )

    chunks, reports = ingest_document(pdf_file, doc_id="sample_pdpl")
    assert len(reports) == 1
    assert reports[0].passed is True
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "sample_pdpl::p1::c1"
    assert chunks[0].page == 1
    assert "data minimization" in chunks[0].text
