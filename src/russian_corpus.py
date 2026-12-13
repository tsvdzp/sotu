import sys

import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from common import RESULTS, split_into_chunks, top_words
from russian import load_texts, preprocess_ru

if len(sys.argv) < 2:
    print("Использование: python 08_russian_corpus.py ПАПКА_С_TXT [ЧИСЛО_ТЕМ]")
    sys.exit(1)

directory = sys.argv[1]
n_topics = int(sys.argv[2]) if len(sys.argv) > 2 else 5

names, texts = load_texts(directory)
if not texts:
    print("В папке нет файлов .txt")
    sys.exit(1)
print(f"Документов: {len(texts)}")

tokens = [preprocess_ru(t) for t in texts]
clean = [" ".join(t) for t in tokens]

tfidf = TfidfVectorizer(max_df=0.8, min_df=1)
X_tfidf = tfidf.fit_transform(clean)
tfidf_terms = tfidf.get_feature_names_out()
rows = []
for name, row in zip(names, X_tfidf):
    scores = row.toarray().ravel()
    top = scores.argsort()[::-1][:10]
    rows.append({"file": name, "top_terms": ", ".join(tfidf_terms[j] for j in top)})
pd.DataFrame(rows).to_csv(RESULTS / "08_ru_tfidf_top_terms.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))

chunks = [c for t in tokens for c in split_into_chunks(t, 100)]
if len(chunks) < n_topics * 5:
    print("Слишком мало текста для тематического моделирования")
    sys.exit(0)

vec = CountVectorizer(min_df=2, max_df=0.5)
X = vec.fit_transform(chunks)
lda = LatentDirichletAllocation(n_components=n_topics, random_state=42, learning_method="batch", max_iter=30)
lda.fit(X)
words = top_words(lda.components_, vec.get_feature_names_out())
for k, w in enumerate(words):
    print(f"Тема {k}: {w}")
pd.DataFrame({"topic": range(n_topics), "top_words": words}).to_csv(RESULTS / "08_ru_topics.csv", index=False)
