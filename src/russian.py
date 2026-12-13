import re
from functools import lru_cache
from pathlib import Path

import nltk
from nltk.corpus import stopwords
from pymorphy3 import MorphAnalyzer

EXTRA_STOPWORDS_RU = {"это", "этот", "который", "весь", "свой", "также", "очень", "мочь", "быть"}

_morph = None
_stop = None


def _ensure():
    global _morph, _stop
    if _morph is None:
        nltk.download("stopwords", quiet=True)
        _morph = MorphAnalyzer()
        _stop = set(stopwords.words("russian")) | EXTRA_STOPWORDS_RU


@lru_cache(maxsize=None)
def lemma(word):
    _ensure()
    return _morph.parse(word)[0].normal_form


def preprocess_ru(text):
    _ensure()
    tokens = re.findall(r"[а-яё]+", text.lower().replace("ё", "е"))
    lemmas = [lemma(t) for t in tokens if len(t) > 2]
    return [t for t in lemmas if t not in _stop and len(t) > 2]


def load_texts(directory):
    paths = sorted(Path(directory).glob("*.txt"))
    return [p.name for p in paths], [p.read_text(encoding="utf-8", errors="ignore") for p in paths]
