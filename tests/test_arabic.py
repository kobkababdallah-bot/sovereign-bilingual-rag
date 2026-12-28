"""Unit tests for Arabic normalization, language detection, and PDF quality checks."""

from rag.arabic import (
    detect_language,
    inspect_arabic_extraction,
    normalize_arabic_for_search,
    repair_arabic_pdf_text,
)


def test_normalize_arabic_for_search_preserves_words_and_unifies_variants():
    raw = "إدارة البَيَانَاتِ الشَخْصِيَّة — المادة ١٢ في المملكـة"
    norm = normalize_arabic_for_search(raw)
    assert "اداره البيانات الشخصيه" in norm
    assert "12" in norm
    assert "المملكه" in norm
    assert "ـ" not in norm


def test_detect_language_classifies_ar_en_and_mixed():
    assert detect_language("نظام حماية البيانات الشخصية في المملكة") == "ar"
    assert detect_language("Personal Data Protection Law in Saudi Arabia") == "en"
    assert detect_language("نظام PDPL لحماية Personal Data") == "mixed"


def test_inspect_arabic_extraction_passes_clean_arabic():
    clean = "يحق للمشترك تقديم اعتراض رسمي على الفاتورة خلال 60 يوما ميلاديا من تاريخ الإصدار."
    report = inspect_arabic_extraction(clean, page=1)
    assert report.passed is True
    assert report.language == "ar"
    assert report.warnings == ()


def test_inspect_arabic_extraction_flags_broken_pdf_artifacts():
    # Arabic presentation forms + replacement character
    broken_forms = "المادة \ufefb\ufee9 الأولى \ufffd من النظام الأساسي لحماية البيانات"
    report_forms = inspect_arabic_extraction(broken_forms, page=2)
    assert report_forms.passed is False
    assert report_forms.presentation_form_count == 2
    assert report_forms.replacement_char_count == 1

    # Isolated single-letter glyph splitting
    spaced = "ا ل م ا د ة ا ل أ و ل ى م ن ن ظ ا م ح م ا ي ة ا ل ب ي ا ن ا ت"
    report_spaced = inspect_arabic_extraction(spaced, page=3)
    assert report_spaced.passed is False
    assert any("excessive_isolated_arabic_letters" in w for w in report_spaced.warnings)

    # Reversed RTL tokens heuristic
    reversed_rtl = "تانايبلا يف ماظن ىلع ةئيهلا نم"
    report_rev = inspect_arabic_extraction(reversed_rtl, page=4)
    assert report_rev.passed is False
    assert any("suspected_rtl_reversal" in w for w in report_rev.warnings)

    # Missing ToUnicode CMap gibberish heuristic (real failure observed on SDAIA pdpl-ar.pdf)
    cmap_garbage = "! 12- ,!'(/F/> ,!X=,(@: HI 7( /b d V5E 2 L<W) 7 / ! V5 / Yv ,!X= ,(@ A; , ! Be LO' @ ! U Vv"
    report_cmap = inspect_arabic_extraction(cmap_garbage, page=5)
    assert report_cmap.passed is False
    assert any("suspected_cmap_garbage_symbols" in w for w in report_cmap.warnings)


def test_repair_arabic_pdf_text_fixes_presentation_forms_and_visual_reversal():
    # Normal-order presentation forms (e.g. pdpl-ir-ar)
    pres_normal = "ﻗﻴﺎم اﻟﻔﺮد ﺑﻨﺸﺮ اﻟﺒﻴﺎﻧﺎت اﻟﺸﺨﺼﻴﺔ ﻓﻲ اﻟﻤﺎدة"
    repaired_normal, notes_normal = repair_arabic_pdf_text(pres_normal)
    assert "البيانات الشخصية" in repaired_normal
    assert "presentation_forms_nfkc_repaired" in notes_normal

    # Visual-order reversed presentation forms (e.g. pdpl-transfer-ar)
    pres_rev = "ﺔﺤﺋﻻ ﻞﻘﻧ تﺎﻧﺎﻴﺒﻟا ﺔﻴﺼﺨﺸﻟا ﻰﻟإ جرﺎﺧ ﺔﻜﻠﻤﻤﻟا ﻲﻓ ةدﺎﻤﻟا"
    repaired_rev, notes_rev = repair_arabic_pdf_text(pres_rev)
    assert "لائحة" in repaired_rev
    assert "البيانات" in repaired_rev
    assert "الشخصية" in repaired_rev
    assert "المملكة" in repaired_rev
    assert "visual_rtl_presentation_forms_repaired" in notes_rev
