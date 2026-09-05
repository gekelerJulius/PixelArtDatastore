import math, numpy as np
from pad import db as padb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
d = padb.connect()
rows = d.execute("SELECT f.image_id, f.style, i.width, i.height, i.pixel_scale,"
 " i.n_colors, i.variant_id FROM image_facets f JOIN images i ON i.id=f.image_id"
 " WHERE f.style IS NOT NULL").fetchall()
caps = dict(d.execute("SELECT image_id, text FROM captions WHERE model='florence2'"))
tags = dict(d.execute("SELECT image_id, text FROM captions WHERE model='wd-tagger'"))
def text(r):
    i=r["image_id"]; px=max(r["width"],r["height"])//max(1,r["pixel_scale"])
    return (f"{tags.get(i,'')} {caps.get(i,'')} SZ{int(math.log2(max(px,1)))} "
            f"NC{int(math.log2(max(r['n_colors'],1)))} AR{round(r['width']/max(r['height'],1),1)}")
X=[text(r) for r in rows]; g=np.array([r["variant_id"] or -r["image_id"] for r in rows])
ys={}
for w in ("abstract","geometric"):
    ys[w]=np.array([w in r["style"].lower().split() for r in rows],int)
print("labels differ on", (ys["abstract"]!=ys["geometric"]).sum(), "of", len(rows))
for w,y in ys.items():
    m=make_pipeline(TfidfVectorizer(min_df=2,sublinear_tf=True),LogisticRegression(max_iter=2000,C=2.0))
    p=cross_val_predict(m,X,y,cv=GroupKFold(5),groups=g,n_jobs=5,method="predict_proba")[:,1]
    print(w, round(roc_auc_score(y,p),4))
