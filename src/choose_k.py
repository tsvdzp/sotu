import matplotlib.pyplot as plt
import pandas as pd
from gensim.corpora import Dictionary
from gensim.models import CoherenceModel
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

from common import RESULTS, build_chunks, load_corpus

K_VALUES = [4, 6, 8, 10, 12, 14]
SEEDS = [0, 1, 2]

chunks, _ = build_chunks(load_corpus(), 150)
vec = CountVectorizer(min_df=5, max_df=0.5)
X = vec.fit_transform(chunks)
terms = vec.get_feature_names_out()

texts = [c.split() for c in chunks]
dictionary = Dictionary(texts)

rows = []
for k in K_VALUES:
    for seed in SEEDS:
        lda = LatentDirichletAllocation(n_components=k, random_state=seed, learning_method="batch", max_iter=30)
        lda.fit(X)
        topics = [[terms[j] for j in comp.argsort()[::-1][:10]] for comp in lda.components_]
        cm = CoherenceModel(topics=topics, texts=texts, dictionary=dictionary, coherence="c_v", processes=1)
        rows.append({"k": k, "seed": seed, "coherence": cm.get_coherence()})
        print(f"K={k} seed={seed} coherence={rows[-1]['coherence']:.3f}")

res = pd.DataFrame(rows)
summary = res.groupby("k")["coherence"].agg(["mean", "std"]).round(3)
summary.to_csv(RESULTS / "05_coherence_by_k.csv")
print(summary)
print("Лучшее K по средней когерентности:", summary["mean"].idxmax())

fig, ax = plt.subplots(figsize=(7, 4))
ax.errorbar(summary.index, summary["mean"], yerr=summary["std"], marker="o", capsize=3)
ax.set_xlabel("Число тем K")
ax.set_ylabel("Когерентность c_v")
ax.set_title("Выбор числа тем")
fig.tight_layout()
fig.savefig(RESULTS / "05_coherence_by_k.png", dpi=150)
