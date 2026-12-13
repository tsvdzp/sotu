import matplotlib.pyplot as plt
import pandas as pd

from common import RESULTS, load_corpus, preprocess

TERMS = ["soviet", "war", "terrorist", "inflation", "health", "tax", "energy"]

df = load_corpus()
df["tokens"] = df["text"].apply(preprocess)
rows = []
for _, r in df.iterrows():
    n = len(r["tokens"])
    row = {"year": r["year"]}
    for t in TERMS:
        row[t] = r["tokens"].count(t) / n * 10_000
    rows.append(row)
trend = pd.DataFrame(rows).set_index("year")
trend.round(1).to_csv(RESULTS / "04_term_trends.csv")

fig, axes = plt.subplots(2, 4, figsize=(13, 5), sharex=True)
for ax, t in zip(axes.ravel(), TERMS):
    ax.plot(trend.index, trend[t], lw=1)
    ax.set_title(t)
axes.ravel()[-1].axis("off")
fig.suptitle("Частота слов на 10 000 слов речи")
fig.tight_layout()
fig.savefig(RESULTS / "04_term_trends.png", dpi=150)
print(trend.rolling(5).mean().iloc[[10, 25, 40, 60]].round(1))
