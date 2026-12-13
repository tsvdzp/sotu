import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

from common import RESULTS, build_chunks, load_corpus, top_words

N_TOPICS = 8

chunks, _ = build_chunks(load_corpus(), 150)
vec = CountVectorizer(ngram_range=(1, 2), min_df=5, max_df=0.5)
X = vec.fit_transform(chunks)
terms = vec.get_feature_names_out()
print(f"Признаков: {len(terms)}")

lda = LatentDirichletAllocation(n_components=N_TOPICS, random_state=42, learning_method="batch", max_iter=30)
lda.fit(X)

words = top_words(lda.components_, terms)
for k, w in enumerate(words):
    print(f"Тема {k}: {w}")
pd.DataFrame({"topic": range(N_TOPICS), "top_words": words}).to_csv(RESULTS / "06_bigram_topics.csv", index=False)
