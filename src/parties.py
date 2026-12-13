import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from common import RESULTS, load_corpus, preprocess

ALPHA0 = 500
MIN_COUNT = 30
TOP = 15

df = load_corpus()
df["clean"] = df["text"].apply(lambda t: " ".join(preprocess(t)))
docs = df.groupby("party")["clean"].apply(" ".join)

vec = CountVectorizer()
counts = vec.fit_transform(docs).toarray().astype(float)
terms = vec.get_feature_names_out()
dem, rep = counts[list(docs.index).index("D")], counts[list(docs.index).index("R")]

total = dem + rep
prior = total / total.sum() * ALPHA0
n_dem, n_rep = dem.sum(), rep.sum()

log_odds_dem = np.log((dem + prior) / (n_dem + ALPHA0 - dem - prior))
log_odds_rep = np.log((rep + prior) / (n_rep + ALPHA0 - rep - prior))
variance = 1 / (dem + prior) + 1 / (rep + prior)
z = (log_odds_dem - log_odds_rep) / np.sqrt(variance)

table = pd.DataFrame({"term": terms, "z": z, "count": total})
table = table[table["count"] >= MIN_COUNT].sort_values("z")
rep_top = table.head(TOP)
dem_top = table.tail(TOP).iloc[::-1]

out = pd.DataFrame({
    "democrat_terms": ", ".join(dem_top["term"]),
    "republican_terms": ", ".join(rep_top["term"]),
}, index=[0])
out.to_csv(RESULTS / "07_party_terms.csv", index=False)
table.to_csv(RESULTS / "07_party_log_odds.csv", index=False)
print("Демократы:", ", ".join(dem_top["term"]))
print("Республиканцы:", ", ".join(rep_top["term"]))
