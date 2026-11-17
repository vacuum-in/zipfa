from zipfa.text import ALPHABETS, detect_script, normalize_text, normalize_word


def test_alphabet_sizes():
    assert len(ALPHABETS["latin"]) == 27
    assert len(ALPHABETS["cyrillic"]) == 48


def test_latin_words():
    assert normalize_word("Hello,", "latin") == "hello"
    assert normalize_word("café", "latin") == "cafe"
    assert normalize_word("Straße", "latin") == "strasse"
    assert normalize_word("don’t", "latin") == "don't"
    assert normalize_word("'tis", "latin") == "tis"
    assert normalize_word("—", "latin") == ""
    assert normalize_word("B2B", "latin") is None
    assert normalize_word("Київ", "latin") is None


def test_cyrillic_words():
    assert normalize_word("П’ять!", "cyrillic") == "п'ять"
    assert normalize_word("Їжак", "cyrillic") == "їжак"
    assert normalize_word("йод", "cyrillic") == "йод"
    assert normalize_word("ґанок", "cyrillic") == "ґанок"
    assert normalize_word("за́мок", "cyrillic") == "замок"  # stress mark removed
    assert normalize_word("iPhone", "cyrillic") is None
    assert normalize_word("2024", "cyrillic") is None


def test_normalize_text_drops_unspellable_words():
    assert normalize_text("Купив iPhone 15 — вчора.", "cyrillic") == "купив вчора"
    assert normalize_text("IT'S  A TEST", "latin") == "it's a test"


def test_detect_script():
    assert detect_script("Купив iPhone вчора") == "cyrillic"
    assert detect_script("I visited Київ") == "latin"
