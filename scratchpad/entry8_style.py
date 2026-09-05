"""Is `style` information, or the model's own phrasing?

The whole-string probe scored 0.237 against a 0.361 majority - worse than the
mode, which is what a 19-class label made of synonyms does to a classifier
("pixel art", "pixel art sprite", "8-bit pixel art" are three classes and one
answer). So ask the field at the level a consumer would actually condition on:
each content word, one binary AUC out of fold, same features and same grouping.
A word a bag of tags already predicts is a word a cheaper pass can write.
"""
import collections, math
import numpy as np
from pad import db as padb, attrs
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

d = padb.connect()
rows = d.execute(
    "SELECT f.image_id, f.style, f.perspective, i.width, i.height, i.pixel_scale,"
    "       i.n_colors, i.variant_id FROM image_facets f JOIN images i"
    " ON i.id=f.image_id WHERE f.style IS NOT NULL").fetchall()
caps = dict(d.execute("SELECT image_id, text FROM captions WHERE model='florence2'"))
tags = dict(d.execute("SELECT image_id, text FROM captions WHERE model='wd-tagger'"))

def text(r):
    i = r["image_id"]
    px = max(r["width"], r["height"]) // max(1, r["pixel_scale"])
    return (f"{tags.get(i,'')} {caps.get(i,'')} SZ{int(math.log2(max(px,1)))} "
            f"NC{int(math.log2(max(r['n_colors'],1)))} "
            f"AR{round(r['width']/max(r['height'],1),1)}")

X = [text(r) for r in rows]
g = np.array([r["variant_id"] or -r["image_id"] for r in rows])
words = collections.Counter(w for r in rows for w in set(r["style"].lower().split()))
print(f"{len(rows)} rows; style vocabulary {len(words)} words\n")
print(f"{'word':<14} {'carries':>8} {'rate':>6} {'oof AUC':>8}")
for w, n in words.most_common(14):
    y = np.array([w in r["style"].lower().split() for r in rows], int)
    if 0.02 > y.mean() or y.mean() > 0.98:
        print(f"{w:<14} {n:>8} {y.mean():>6.3f}  (too one-sided to score)")
        continue
    m = make_pipeline(TfidfVectorizer(min_df=2, sublinear_tf=True),
                      LogisticRegression(max_iter=2000, C=2.0))
    p = cross_val_predict(m, X, y, cv=GroupKFold(5), groups=g, n_jobs=5,
                          method="predict_proba")[:, 1]
    print(f"{w:<14} {n:>8} {y.mean():>6.3f} {roc_auc_score(y, p):>8.3f}")
