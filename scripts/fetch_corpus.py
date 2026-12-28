"""Reproducible downloader for the public Saudi regulatory & telecom AR/EN corpus.

Downloads official public PDFs into corpus/raw/ (gitignored — PDFs are not redistributed
in git), verifies %PDF header and page count via pypdf, and computes SHA-256 checksums
for corpus/PROVENANCE.md.
"""

from __future__ import annotations

import hashlib
import json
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


def fetch_all(output_dir: Path = Path("corpus/raw")) -> list[dict[str, object]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    retrieved_at = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        )
    }

    records: list[dict[str, object]] = []
    with httpx.Client(follow_redirects=True, timeout=60.0, headers=headers) as client:
        for src in CORPUS_SOURCES:
            dest = output_dir / f"{src.doc_id}.pdf"
            rec: dict[str, object] = asdict(src)
            rec["retrieved_date"] = retrieved_at
            rec["local_path"] = str(dest)
            try:
                resp = client.get(src.source_url)
                resp.raise_for_status()
                content = resp.content
                if not content.startswith(b"%PDF-"):
                    raise ValueError(
                        f"Downloaded payload is not a PDF (content-type={resp.headers.get('content-type')})"
                    )
                dest.write_bytes(content)
                digest = sha256_bytes(content)
                pages = len(PdfReader(str(dest)).pages)
                rec["status"] = "downloaded"
                rec["bytes"] = len(content)
                rec["pages"] = pages
                rec["sha256"] = digest
                print(
                    f"[OK] {src.doc_id:18s} | {pages:3d} pages | {len(content):8d} B | sha256={digest[:16]}...",
                    flush=True,
                )
            except Exception as exc:
                rec["status"] = f"error: {exc}"
                rec["bytes"] = 0
                rec["pages"] = 0
                rec["sha256"] = ""
                print(f"[ERR] {src.doc_id:18s} | {exc}", flush=True)
            records.append(rec)

    report_path = output_dir / "fetch_report.json"
    report_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return records


if __name__ == "__main__":
    fetch_all()
