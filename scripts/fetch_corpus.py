"""Reproducible, idempotent downloader for the public Saudi regulatory & telecom AR/EN corpus.

Downloads official public documents into corpus/raw/ (gitignored — files are not redistributed
in git), verifies PDF headers / clean Arabic HTML statutory extraction, and computes SHA-256
checksums for corpus/PROVENANCE.md.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import httpx
from pypdf import PdfReader


@dataclass(frozen=True)
class CorpusSource:
    doc_id: str
    title: str
    language: str
    issuer: str
    source_url: str
    license_note: str
    why_included: str
    file_format: str = "pdf"


CORPUS_SOURCES: tuple[CorpusSource, ...] = (
    CorpusSource(
        doc_id="pdpl-en",
        title="Personal Data Protection Law (PDPL), Royal Decree M/19 as amended M/148",
        language="en",
        issuer="SDAIA",
        source_url="https://sdaia.gov.sa/en/SDAIA/about/Documents/PersonalDataProtectionLaw.pdf",
        license_note="Official public Saudi legislation text (SDAIA); not redistributed in git; cite issuer and URL.",
        why_included="Core Saudi data-protection statute; English & cross-lingual retrieval slices.",
    ),
    CorpusSource(
        doc_id="pdpl-ar",
        title="نظام حماية البيانات الشخصية",
        language="ar",
        issuer="Bureau of Experts (BOE) / Council of Ministers",
        source_url="https://laws.boe.gov.sa/BoeLaws/Laws/LawDetails/b7cfae89-828e-4994-b167-adaa00e37188/1",
        license_note="Official public Saudi legislation text (binding Arabic, BOE); SDAIA PDF failed pypdf CMap audit; not redistributed in git.",
        why_included="Binding Arabic statute; MSA and dialect questions target this text.",
        file_format="boe_html",
    ),
    CorpusSource(
        doc_id="pdpl-ir-en",
        title="Implementing Regulation of the Personal Data Protection Law",
        language="en",
        issuer="SDAIA",
        source_url="https://sdaia.gov.sa/en/SDAIA/about/Documents/ImplementingRegulationPersonalDataProtectionLaw.pdf",
        license_note="Official public Saudi regulatory text (SDAIA); not redistributed in git.",
        why_included="Operational deadlines (30-day rights requests, 72-hour breach notification).",
    ),
    CorpusSource(
        doc_id="pdpl-ir-ar",
        title="اللائحة التنفيذية لنظام حماية البيانات الشخصية",
        language="ar",
        issuer="SDAIA",
        source_url="https://sdaia.gov.sa/ar/SDAIA/about/Documents/ImplementingRegulationPersonalDataProtectionLawAr.pdf",
        license_note="Official public Saudi regulatory text (binding Arabic, SDAIA); not redistributed in git.",
        why_included="Arabic operational compliance details and deadlines.",
    ),
    CorpusSource(
        doc_id="pdpl-transfer-en",
        title="Regulation on Personal Data Transfer Outside the Kingdom",
        language="en",
        issuer="SDAIA",
        source_url="https://sdaia.gov.sa/Documents/RegulationonPersonalDataEN.pdf",
        license_note="Official public Saudi regulatory text (SDAIA); not redistributed in git.",
        why_included="Cross-border transfer rules & safeguards relevant to sovereign local-first design.",
    ),
    CorpusSource(
        doc_id="pdpl-transfer-ar",
        title="لائحة نقل البيانات الشخصية إلى خارج المملكة",
        language="ar",
        issuer="SDAIA",
        source_url="https://sdaia.gov.sa/Documents/RegulationonPersonalDataAR.pdf",
        license_note="Official public Saudi regulatory text (binding Arabic, SDAIA); not redistributed in git.",
        why_included="Arabic cross-border transfer requirements.",
    ),
    CorpusSource(
        doc_id="nca-ecc-en",
        title="Essential Cybersecurity Controls (ECC-2:2024)",
        language="en",
        issuer="NCA",
        source_url="https://cdn.nca.gov.sa/api/files/public/upload/86e09090-44e4-481f-bc28-355673607654_ECC--2024-EN.pdf",
        license_note="Official public NCA regulatory controls; not redistributed in git; cite NCA and URL.",
        why_included="4 domains / 108 controls for cybersecurity governance, cloud, and defense slices.",
    ),
    CorpusSource(
        doc_id="nca-ecc-ar",
        title="الضوابط الأساسية للأمن السيبراني (ECC-2:2024)",
        language="ar",
        issuer="NCA",
        source_url="https://cdn.nca.gov.sa/api/files/public/upload/29a9e86a-595f-4af9-8db5-88715a458a14_ECC-2-2024---NCA.pdf",
        license_note="Official public NCA regulatory controls (binding Arabic); not redistributed in git.",
        why_included="Arabic cybersecurity controls and cross-lingual ECC queries.",
    ),
    CorpusSource(
        doc_id="telecom-law-en",
        title="Telecommunications and Information Technology Law (Royal Decree M/106)",
        language="en",
        issuer="MCIT / CST",
        source_url="https://www.mcit.gov.sa/sites/default/files/2024-01/Law%20of%20TIT-V2%20-.pdf",
        license_note="Official public Saudi telecom statute (MCIT/CST); not redistributed in git.",
        why_included="Saudi telecom regulatory grounding matching author's telecom domain background.",
    ),
    CorpusSource(
        doc_id="telecom-law-ar",
        title="نظام الاتصالات وتقنية المعلومات",
        language="ar",
        issuer="MCIT / CST",
        source_url="https://www.mcit.gov.sa/sites/default/files/2023-12/%D9%86%D8%B8%D8%A7%D9%85%20%D8%A7%D9%84%D8%A7%D8%AA%D8%B5%D8%A7%D9%84%D8%A7%D8%AA%20%D9%88%D8%AA%D9%82%D9%86%D9%8A%D8%A9%20%D8%A7%D9%84%D9%85%D8%B9%D9%84%D9%88%D9%85%D8%A7%D8%AA.pdf",
        license_note="Official public Saudi telecom statute (binding Arabic, MCIT/CST); not redistributed in git.",
        why_included="Arabic telecom regulatory grounding.",
    ),
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _extract_boe_statute_text(raw_html: str) -> str:
    body = re.sub(r"<script[\s\S]*?</script>|<style[\s\S]*?</style>", " ", raw_html, flags=re.I)
    body = re.sub(r"<(?:p|div|h1|h2|h3|h4|li|br|tr)[^>]*>", "\n", body, flags=re.I)
    text = html.unescape(re.sub(r"<[^>]+>", " ", body))
    lines = [re.sub(r"[ \t]+", " ", l).strip() for l in text.splitlines()]
    lines = [l for l in lines if l]

    start_idx = 0
    for i, line in enumerate(lines):
        if "المادة الأولى" in line:
            start_idx = max(0, i - 2)
            break

    cut = len(lines)
    stop_markers = (
        "إرسال ملاحظة",
        "حقل المادة مطلوب",
        "data-val-required",
        "طباعة النظام",
        "مشاركة النظام",
        "الأنظمة المرتبطة",
        "تعديل النظام",
        "حفظ كـ",
    )
    for i in range(start_idx, len(lines)):
        if any(tok in lines[i] for tok in stop_markers):
            cut = i
            break

    clean = [
        l
        for l in lines[start_idx:cut]
        if "<" not in l and "data-val-" not in l and l not in ("نسخ رابط المادة", "نسخ", "طباعة", "تعديل", "بحث", "الإسم")
    ]
    header = "نظام حماية البيانات الشخصية (النص الرسمي — هيئة الخبراء بمجلس الوزراء)"
    return "\n\n".join([header, *clean]) + "\n"


def _build_ssl_context():
    try:
        import ssl
        import truststore

        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except Exception:
        return True


def fetch_all(
    output_dir: Path = Path("corpus/raw"),
    force: bool = False,
    progress_cb: Callable[[str], None] | None = None,
) -> list[dict[str, object]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    retrieved_at = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        )
    }

    def notify(msg: str) -> None:
        print(msg, flush=True)
        if progress_cb:
            progress_cb(msg)

    verify_cfg = _build_ssl_context()
    records: list[dict[str, object]] = []
    with httpx.Client(follow_redirects=True, timeout=60.0, headers=headers, verify=verify_cfg) as client:
        for idx, src in enumerate(CORPUS_SOURCES, start=1):
            ext = "txt" if src.file_format == "boe_html" else "pdf"
            dest = output_dir / f"{src.doc_id}.{ext}"
            rec: dict[str, object] = asdict(src)
            rec["retrieved_date"] = retrieved_at
            rec["local_path"] = str(dest)

            if not force and dest.exists() and dest.stat().st_size > 1000:
                content = dest.read_bytes()
                pages = 1 if ext == "txt" else len(PdfReader(str(dest)).pages)
                digest = sha256_bytes(content)
                rec.update(status="cached", bytes=len(content), pages=pages, sha256=digest)
                notify(f"[{idx}/{len(CORPUS_SOURCES)}] [CACHED] {src.doc_id} ({pages}p)")
                records.append(rec)
                continue

            try:
                notify(f"[{idx}/{len(CORPUS_SOURCES)}] Downloading {src.doc_id} from {src.issuer}...")
                resp = client.get(src.source_url)
                resp.raise_for_status()
                if src.file_format == "boe_html":
                    clean_text = _extract_boe_statute_text(resp.text)
                    content = clean_text.encode("utf-8")
                    dest.write_bytes(content)
                    pages = 1
                else:
                    content = resp.content
                    if not content.startswith(b"%PDF-"):
                        raise ValueError(
                            f"Downloaded payload is not a PDF (content-type={resp.headers.get('content-type')})"
                        )
                    dest.write_bytes(content)
                    pages = len(PdfReader(str(dest)).pages)

                digest = sha256_bytes(content)
                rec.update(status="downloaded", bytes=len(content), pages=pages, sha256=digest)
                notify(f"[OK] {src.doc_id:18s} | {pages:3d}p | {len(content):8d} B | sha256={digest[:16]}...")
            except Exception as exc:
                rec.update(status=f"error: {exc}", bytes=0, pages=0, sha256="")
                notify(f"[WARN] {src.doc_id:18s} | {exc}")
            records.append(rec)

    report_path = output_dir / "fetch_report.json"
    report_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return records


if __name__ == "__main__":
    fetch_all()
