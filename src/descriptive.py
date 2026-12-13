import matplotlib.pyplot as plt

from common import RESULTS, load_corpus, preprocess

df = load_corpus()
df["tokens"] = df["text"].apply(preprocess)
df["n_tokens"] = df["tokens"].apply(len)
df["ttr"] = df["tokens"].apply(lambda t: len(set(t)) / len(t))

summary = df[["year", "president", "party", "n_tokens", "ttr"]]
summary.to_csv(RESULTS / "01_speech_stats.csv", index=False)
print(summary.groupby(df["decade"])[["n_tokens", "ttr"]].mean().round(3))

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(df["year"], df["n_tokens"], marker="o", ms=3)
ax.set_xlabel("Год")
ax.set_ylabel("Слов после очистки")
ax.set_title("Длина речей о положении страны (после предобработки)")
fig.tight_layout()
fig.savefig(RESULTS / "01_speech_length.png", dpi=150)
