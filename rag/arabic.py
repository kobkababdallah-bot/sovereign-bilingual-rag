"""Arabic text normalization, PDF repair, language detection, and extraction quality checks."""

from __future__ import annotations

import re
import unicodedata

from rag.models import ExtractionQualityReport

# Unicode ranges
_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A\u0671]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
_ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_PRESENTATION_FORMS_RE = re.compile(r"[\uFB50-\uFDFF\uFE70-\uFEFF]")
_PRESENTATION_TOKEN_RE = re.compile(r"[\uFB50-\uFDFF\uFE70-\uFEFF\u0621-\u064A\u0640]+")
_MULTI_TATWEEL_RE = re.compile(r"\u0640{2,}")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[0-9A-Za-z\u0621-\u064A]+")
_SYMBOL_GARBAGE_RE = re.compile(r"[!\"#$%&'()*+,./:;<=>?@\[\\\]^_`{|}~]")

_ALEF_MAP = str.maketrans(
    {
        "\u0622": "\u0627",  # آ -> ا
        "\u0623": "\u0627",  # أ -> ا
        "\u0625": "\u0627",  # إ -> ا
        "\u0671": "\u0627",  # ٱ -> ا
        "\u0649": "\u064a",  # ى -> ي
        "\u0629": "\u0647",  # ة -> ه
        "\u0640": "",        # tatweel ـ
        # Arabic-Indic digits -> Western digits
        "\u0660": "0",
        "\u0661": "1",
        "\u0662": "2",
        "\u0663": "3",
        "\u0664": "4",
        "\u0665": "5",
        "\u0666": "6",
        "\u0667": "7",
        "\u0668": "8",
        "\u0669": "9",
    }
)

# Common short Arabic words reversed by visual-order PDF extraction
_REVERSED_ARABIC_MARKERS = frozenset(
    {
        "يف",          # في
        "نم",          # من
        "ىلع",         # على
        "يلع",         # على (normalized)
        "ىلا",         # إلى
        "يلا",         # إلى (normalized)
        "تانايبلا",    # البيانات
        "ماظن",        # نظام
        "ةئيهلا",      # الهيئة
        "ةداملا",      # المادة
        "هداملا",      # المادة (normalized)
        "ةحئلالا",     # اللائحة
        "ةكلمملا",     # المملكة
        "ةيصخشلا",     # الشخصية
        "ةيامح",       # حماية
    }
)

_NORMAL_ARABIC_MARKERS = frozenset(
    {"في", "من", "علي", "على", "الي", "إلى", "البيانات", "نظام", "الماده", "المادة", "اللائحه"}
)

# Normalized bilingual stopwords (Arabic normalized forms + English function words)
STOPWORDS_AR_EN = frozenset(
    {
        # English function words
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
        "from", "has", "have", "how", "in", "is", "it", "its", "many", "may", "my",
        "of", "on", "or", "our", "should", "that", "the", "their", "this", "to",
        "was", "were", "what", "when", "where", "which", "who", "why", "will", "with",
        "you", "your",
        # Arabic normalized function words (Alef/Teh Marbuta/Alef Maqsura normalized)
        "في", "من", "علي", "الي", "عن", "مع", "ان", "او", "و", "ما", "هل", "كيف",
        "متي", "اين", "كم", "هو", "هي", "هم", "هذا", "هذه", "ذلك", "تلك", "التي",
        "الذي", "قد", "لم", "لن", "لا", "كان", "كانت", "يكون", "يتم", "بعد", "قبل",
        "عند", "عبر", "دون", "لو", "فيها", "منها", "اليها",
    }
)


# Only strip non-semantic PDF classification stamps / watermarks (never document titles)
_BOILERPLATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"Document\s+classification\s*:\s*Public", re.IGNORECASE),
    re.compile(r"Public\s*:?\s*Classification\s+Document", re.IGNORECASE),
    re.compile(r"TLP\s*:\s*White", re.IGNORECASE),
    re.compile(r"مقيد\s*[-–]\s*(?:محدود|دودحم)"),
    re.compile(r"تصنيف\s+الوثيقة\s*:\s*عام"),
    re.compile(r"إشارة\s+المشاركة\s*:\s*أبيض"),
    re.compile(r"(?:!\s*){2,}"),
)


def strip_regulatory_boilerplate(text: str) -> str:
    """Strip repeated PDF running headers/footers for search & embedding representations only.

    Never mutates verbatim chunk.text used for citations or shifts chunk boundaries.
    """
    cleaned = text
    for pattern in _BOILERPLATE_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned or text.strip()


def normalize_arabic_for_search(text: str) -> str:
    """Normalize Arabic & Latin text for search indexing only.

    Applies NFKC first so Arabic Presentation Forms (U+FB50-U+FEFF) unify with
    canonical Arabic letters. Never overwrite display citations with this output.
    """
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = _CONTROL_CHARS_RE.sub("", cleaned)
    cleaned = _ARABIC_DIACRITICS_RE.sub("", cleaned)
    cleaned = cleaned.translate(_ALEF_MAP)
    cleaned = cleaned.lower()
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def tokenize_for_search(text: str) -> list[str]:
    """Tokenize bilingual Arabic/English text after search normalization."""
    normalized = normalize_arabic_for_search(text)
    return _TOKEN_RE.findall(normalized)


def tokenize_content_terms(text: str) -> list[str]:
    """Return non-stopword bilingual content terms for BM25 and evidence checks."""
    tokens = tokenize_for_search(text)
    return [tok for tok in tokens if tok not in STOPWORDS_AR_EN and (len(tok) > 1 or tok.isdigit())]


def detect_language(text: str) -> str:
    """Classify text language as 'ar', 'en', 'mixed', or 'unknown'."""
    canonical = unicodedata.normalize("NFKC", text)
    ar_count = len(_ARABIC_LETTER_RE.findall(canonical))
    en_count = len(_LATIN_LETTER_RE.findall(canonical))
    total = ar_count + en_count
    if total == 0:
        return "unknown"
    ar_ratio = ar_count / total
    if ar_ratio >= 0.70:
        return "ar"
    if ar_ratio <= 0.30:
        return "en"
    return "mixed"


def _is_visual_reversed_arabic(nfkc_text: str) -> bool:
    """Return True when Arabic tokens are predominantly stored in visual reversed order."""
    tokens = re.findall(r"[\u0621-\u064A\u0671]+", nfkc_text)
    if len(tokens) < 4:
        return False
    norm_tokens = [normalize_arabic_for_search(t) for t in tokens]
    rev_hits = sum(1 for t in norm_tokens if t in _REVERSED_ARABIC_MARKERS)
    normal_hits = sum(1 for t in norm_tokens if t in _NORMAL_ARABIC_MARKERS)
    return rev_hits >= 2 and rev_hits > normal_hits


def repair_arabic_pdf_text(raw_text: str) -> tuple[str, list[str]]:
    """Repair common Arabic PDF extraction artifacts while preserving readable display text.

    Handles:
    1. NUL/control bytes left by unmapped ligatures.
    2. Unicode Arabic Presentation Forms (U+FB50-U+FEFF) via NFKC.
    3. Visual-order reversed presentation-form tokens (reverses only presentation-form
       runs on pages detected as visually reversed, leaving logical Unicode tokens intact).
    4. Decorative kashida/tatweel runs (e.g. 'نـظــــــام' -> 'نظام').
    """
    notes: list[str] = []
    cleaned = _CONTROL_CHARS_RE.sub("", raw_text)
    if cleaned != raw_text:
        notes.append("control_chars_stripped")

    has_pres_forms = bool(_PRESENTATION_FORMS_RE.search(cleaned))
    nfkc_preview = unicodedata.normalize("NFKC", cleaned)

    if has_pres_forms and _is_visual_reversed_arabic(nfkc_preview):
        def _reverse_pres_token(match: re.Match[str]) -> str:
            tok = match.group(0)
            # Reverse presentation-form codepoints BEFORE NFKC so 2-char ligatures
            # (e.g. Lam-Alef ﻻ -> لا) stay in logical order after NFKC expansion.
            if _PRESENTATION_FORMS_RE.search(tok):
                raw_rev = tok.replace("\u0640", "")[::-1]
                return unicodedata.normalize("NFKC", raw_rev)
            return unicodedata.normalize("NFKC", tok)

        cleaned = _PRESENTATION_TOKEN_RE.sub(_reverse_pres_token, cleaned)
        cleaned = unicodedata.normalize("NFKC", cleaned)
        notes.append("visual_rtl_presentation_forms_repaired")
    elif has_pres_forms:
        cleaned = unicodedata.normalize("NFKC", cleaned)
        notes.append("presentation_forms_nfkc_repaired")

    # Collapse decorative kashida padding (2+ tatweels or spaced tatweels)
    if "\u0640" in cleaned:
        cleaned = re.sub(r"\s*\u0640+\s*", "", cleaned)
        notes.append("kashida_stripped")

    # Normalize excessive spaces per line without destroying paragraph breaks
    lines = [re.sub(r"[ \t]{2,}", " ", line).strip() for line in cleaned.splitlines()]
    repaired = "\n".join(lines).strip()
    return repaired, notes


def inspect_arabic_extraction(text: str, page: int = 1) -> ExtractionQualityReport:
    """Detect Arabic PDF extraction failures (mojibake, CMap garbage, presentation forms, RTL reversal)."""
    stripped = text.strip()
    char_count = len(stripped)
    canonical = unicodedata.normalize("NFKC", stripped)
    ar_count = len(_ARABIC_LETTER_RE.findall(canonical))
    en_count = len(_LATIN_LETTER_RE.findall(canonical))
    letter_total = ar_count + en_count
    arabic_ratio = (ar_count / letter_total) if letter_total > 0 else 0.0
    language = detect_language(stripped)

    presentation_form_count = len(_PRESENTATION_FORMS_RE.findall(stripped))
    replacement_char_count = stripped.count("\ufffd")

    ar_tokens = re.findall(r"[\u0621-\u064A\u0671]+", canonical)
    single_ar_tokens = sum(1 for tok in ar_tokens if len(tok) == 1)
    isolated_letter_ratio = (single_ar_tokens / len(ar_tokens)) if ar_tokens else 0.0

    reversed_hits = 0
    if ar_tokens:
        norm_tokens = [normalize_arabic_for_search(t) for t in ar_tokens]
        normal_hits = sum(1 for t in norm_tokens if t in _NORMAL_ARABIC_MARKERS)
        rev_count = sum(1 for t in norm_tokens if t in _REVERSED_ARABIC_MARKERS)
        if rev_count >= 2 and rev_count > normal_hits:
            reversed_hits = rev_count

    # Missing ToUnicode CMap / garbled symbol encoding heuristic
    non_space = re.sub(r"\s+", "", stripped)
    symbol_ratio = (
        len(_SYMBOL_GARBAGE_RE.findall(non_space)) / len(non_space) if non_space else 0.0
    )

    warnings: list[str] = []
    if char_count < 20:
        warnings.append("empty_or_near_empty_page")
    if replacement_char_count > 0:
        warnings.append(f"replacement_chars_detected:{replacement_char_count}")
    if presentation_form_count > 0:
        warnings.append(f"arabic_presentation_forms_detected:{presentation_form_count}")
    if len(ar_tokens) >= 8 and isolated_letter_ratio > 0.35:
        warnings.append(f"excessive_isolated_arabic_letters:{isolated_letter_ratio:.2f}")
    if reversed_hits > 0:
        warnings.append(f"suspected_rtl_reversal:{reversed_hits}")
    if len(non_space) >= 40 and symbol_ratio > 0.28:
        warnings.append(f"suspected_cmap_garbage_symbols:{symbol_ratio:.2f}")

    passed = len(warnings) == 0
    return ExtractionQualityReport(
        page=page,
        language=language,
        char_count=char_count,
        arabic_ratio=round(arabic_ratio, 4),
        presentation_form_count=presentation_form_count,
        replacement_char_count=replacement_char_count,
        isolated_letter_ratio=round(isolated_letter_ratio, 4),
        reversed_token_hits=reversed_hits,
        passed=passed,
        warnings=tuple(warnings),
    )
