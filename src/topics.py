import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

from common import RESULTS, build_chunks, load_corpus, top_words

N_TOPICS = 8
CHUNK = 150

chunks, meta = build_chunks(load_corpus(), CHUNK)
print(f"Фрагментов: {len(chunks)}")

vec = CountVectorizer(min_df=5, max_df=0.5)
X = vec.fit_transform(chunks)
terms = vec.get_feature_names_out()

lda = LatentDirichletAllocation(n_components=N_TOPICS, random_state=42, learning_method="batch", max_iter=30)
doc_topic = lda.fit_transform(X)

words = top_words(lda.components_, terms)
for k, w in enumerate(words):
    print(f"Тема {k}: {w}")
pd.DataFrame({"topic": range(N_TOPICS), "top_words": words}).to_csv(RESULTS / "03_topics_top_words.csv", index=False)

share = pd.DataFrame(doc_topic, columns=[f"T{k}" for k in range(N_TOPICS)])
share["decade"] = meta["decade"].values
by_decade = share.groupby("decade").mean()
by_decade.round(3).to_csv(RESULTS / "03_topic_share_by_decade.csv")

fig, ax = plt.subplots(figsize=(9, 4.5))
im = ax.imshow(by_decade.T.values, aspect="auto", cmap="Blues")
ax.set_xticks(range(len(by_decade)), by_decade.index)
ax.set_yticks(range(N_TOPICS), [f"T{k}" for k in range(N_TOPICS)])
ax.set_title("Доля тем в речах по десятилетиям")
fig.colorbar(im, ax=ax, label="средняя доля")
fig.tight_layout()
fig.savefig(RESULTS / "03_topic_share_by_decade.png", dpi=150)
print(by_decade.round(2))
