import pytest

from common import PARTY, build_chunks, load_corpus, normalize_president, preprocess, split_into_chunks
from russian import lemma, preprocess_ru


def test_removes_stopwords_and_short_tokens():
    tokens = preprocess("The economy is in a good shape and we will grow")
    assert "the" not in tokens
    assert "is" not in tokens
    assert "economy" in tokens


def test_lemmatization():
    assert "child" in preprocess("The children need schools")
    assert "school" in preprocess("The children need schools")


def test_merges_vietnam_spelling():
    assert preprocess("Viet Nam and Vietnam") == ["vietnam", "vietnam"]


def test_drops_transcript_annotations():
    assert preprocess("Thank you. (Applause) Laughter") == ["thank"]


def test_empty_text():
    assert preprocess("") == []


def test_split_into_chunks_drops_remainder():
    chunks = split_into_chunks(["a"] * 25, 10)
    assert len(chunks) == 2
    assert all(len(c.split()) == 10 for c in chunks)


def test_split_into_chunks_short_text():
    assert split_into_chunks(["a"] * 5, 10) == []


@pytest.mark.parametrize("raw,expected", [
    ("Johnson-1", "Johnson"),
    ("GWBush-2", "GWBush"),
    ("Bush", "HWBush"),
    ("Truman", "Truman"),
])
def test_normalize_president(raw, expected):
    assert normalize_president(raw) == expected


def test_corpus_loads_with_known_parties():
    df = load_corpus()
    assert len(df) == 65
    assert set(df["party"]) == {"D", "R"}
    assert set(df["president"]) <= set(PARTY)
    assert df["year"].min() == 1945 and df["year"].max() == 2006


def test_build_chunks_metadata_matches():
    df = load_corpus().head(3)
    chunks, meta = build_chunks(df, 100)
    assert len(chunks) == len(meta)
    assert all(len(c.split()) == 100 for c in chunks)


def test_russian_lemma():
    assert lemma("книги") == "книга"


def test_russian_preprocess_removes_stopwords_and_lemmatizes():
    tokens = preprocess_ru("Книги лежали на столе, и это было хорошо")
    assert "книга" in tokens
    assert "стол" in tokens
    assert "на" not in tokens
    assert "это" not in tokens


def test_russian_preprocess_ignores_latin_and_digits():
    assert preprocess_ru("Python 3.12 и NLP") == []
