import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from common import RESULTS, load_corpus, preprocess

df = load_corpus()
df["clean"] = df["text"].apply(lambda t: " ".join(preprocess(t)))
decades = df.groupby("decade")["clean"].apply(" ".join)

vec = TfidfVectorizer(max_df=0.7, min_df=1)
X = vec.fit_transform(decades)
terms = vec.get_feature_names_out()

rows = []
for i, decade in enumerate(decades.index):
    scores = X[i].toarray().ravel()
    top = scores.argsort()[::-1][:10]
    rows.append({"decade": decade, "top_terms": ", ".join(terms[j] for j in top)})

out = pd.DataFrame(rows)
out.to_csv(RESULTS / "02_tfidf_top_terms_by_decade.csv", index=False)
pd.set_option("display.max_colwidth", None, "display.width", 200)
print(out.to_string(index=False))
