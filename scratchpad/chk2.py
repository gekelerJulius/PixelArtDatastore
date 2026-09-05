import math, numpy as np, collections
from pad import db as padb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
exec(open("scratchpad/chk.py").read().split('ys={}')[0])
ya=np.array([ "abstract" in r["style"].lower().split() for r in rows],int)
yg=np.array([ "geometric" in r["style"].lower().split() for r in rows],int)
gk=GroupKFold(5)
for i,(tr,te) in enumerate(gk.split(X,ya,g)):
    print(i,"test",len(te),"abs+",ya[te].sum(),"geo+",yg[te].sum(),
          "train abs+",ya[tr].sum(),"geo+",yg[tr].sum())
def auc(y):
    m=make_pipeline(TfidfVectorizer(min_df=2,sublinear_tf=True),LogisticRegression(max_iter=2000,C=2.0))
    p=cross_val_predict(m,X,y,cv=GroupKFold(5),groups=g,n_jobs=5,method="predict_proba")[:,1]
    per=[roc_auc_score(y[te],p[te]) for _,te in gk.split(X,y,g) if 0<y[te].sum()<len(te)]
    return roc_auc_score(y,p), [round(x,3) for x in per]
print("abstract ",auc(ya))
print("geometric",auc(yg))
