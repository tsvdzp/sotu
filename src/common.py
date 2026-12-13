import re
from pathlib import Path

import nltk
import pandas as pd
from nltk.corpus import state_union, stopwords
from nltk.stem import WordNetLemmatizer

RESULTS = Path(__file__).resolve().parent.parent / "results"
RESULTS.mkdir(exist_ok=True)

EXTRA_STOPWORDS = {
    "mr", "madam", "congress", "president", "member", "year", "must", "make",
    "us", "also", "one", "would", "will", "may", "upon", "let", "say", "need",
    "new", "american", "america", "nation", "government", "country", "people",
    "applause", "laughter", "xand", "xthe", "xnot", "page",
}

PARTY = {
    "Truman": "D",
    "Eisenhower": "R",
    "Kennedy": "D",
    "Johnson": "D",
    "Nixon": "R",
    "Ford": "R",
    "Carter": "D",
    "Reagan": "R",
    "HWBush": "R",
    "Clinton": "D",
    "GWBush": "R",
}

_lemmatizer = None
_stop = None


def ensure_nltk_data():
    for pkg in ("state_union", "stopwords", "wordnet", "omw-1.4"):
        nltk.download(pkg, quiet=True)


def normalize_president(raw):
    name = re.sub(r"-\d+$", "", raw)
    return "HWBush" if name == "Bush" else name


def load_corpus():
    ensure_nltk_data()
    rows = []
    for file_id in state_union.fileids():
        m = re.match(r"(\d{4})-(.+)\.txt", file_id)
        year = int(m.group(1))
        president = normalize_president(m.group(2))
        rows.append({
            "file": file_id,
            "year": year,
            "president": president,
            "party": PARTY[president],
            "decade": f"{year // 10 * 10}s",
            "text": state_union.raw(file_id),
        })
    return pd.DataFrame(rows).sort_values(["year", "file"]).reset_index(drop=True)


def preprocess(text):
    global _lemmatizer, _stop
    if _lemmatizer is None:
        _lemmatizer = WordNetLemmatizer()
        _stop = set(stopwords.words("english")) | EXTRA_STOPWORDS
    text = text.lower().replace("viet nam", "vietnam")
    tokens = re.findall(r"[a-z]+", text)
    tokens = [t for t in tokens if len(t) > 2 and t not in _stop]
    lemmas = [_lemmatizer.lemmatize(t) for t in tokens]
    return [t for t in lemmas if t not in _stop]


def split_into_chunks(tokens, size):
    return [" ".join(tokens[i:i + size]) for i in range(0, len(tokens) - size + 1, size)]


def build_chunks(df, size=150):
    chunks, meta = [], []
    for _, row in df.iterrows():
        for chunk in split_into_chunks(preprocess(row["text"]), size):
            chunks.append(chunk)
            meta.append({"year": row["year"], "decade": row["decade"], "party": row["party"]})
    return chunks, pd.DataFrame(meta)


def top_words(components, terms, n=12):
    return [", ".join(terms[j] for j in comp.argsort()[::-1][:n]) for comp in components]
