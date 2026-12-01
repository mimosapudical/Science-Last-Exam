"""Discovery-only qualification of a fixed reference-label mapper; no outcome-gene access."""
import argparse
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
from scipy import sparse
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import f1_score, recall_score
from sklearn.preprocessing import normalize
from public_input_summary_r07 import strings

SOURCE_SHA="c0d7e00dc1bf91fb7682413730f7b6cec43dfb5a5d977c7bc3b517197adda39a"
SEED=20261201
N_CLASSES=8
FOLDS=5

def transform(x):
    x=x.astype(np.float32).tocsr(copy=True)
    if not np.isfinite(x.data).all() or np.any(x.data<0):
        raise ValueError("non-finite or negative counts")
    depth=np.asarray(x.sum(axis=1)).ravel()
    good=depth>0
    scale=np.divide(10000.,depth,out=np.zeros_like(depth),where=good)
    x=x.multiply(scale[:,None]).tocsr()
    x.data=np.log1p(x.data)
    return normalize(x,norm="l2").tocsr(),good

def load_discovery(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=SOURCE_SHA:
            raise ValueError("unexpected discovery source")
    with h5py.File(path,"r") as f:
        obs=f["obs"]; d,g,k=(strings(obs[key]) for key in ("Islet","disease","Clusters"))
        if any(np.any(a=="") for a in (d,g,k)):
            raise ValueError("missing labels")
        if len(d)!=99029 or len(np.unique(d))!=48 or set(k)!=set("C"+str(i) for i in range(8)):
            raise ValueError("unexpected dataset dimensions or label vocabulary")
        v=f["var"]; rv=f["raw/var"]; raw=f["raw/X"]
        ids=strings(v[v.attrs["_index"]]); rid=strings(rv[rv.attrs["_index"]])
        flag=strings(v["vst.variable"])
        if set(flag)!={"0","1"} or (flag=="1").sum()!=1989 or not np.array_equal(ids,rid):
            raise ValueError("unexpected gene mask/alignment")
        if raw.attrs.get("encoding-type") not in ("csr_matrix",b"csr_matrix"):
            raise ValueError("raw CSR required")
        if tuple(raw.attrs["shape"])!=(len(d),len(ids)):
            raise ValueError("raw shape mismatch")
        # Only mapping-panel values enter the model. No outcome statistics are computed.
        use=np.flatnonzero(flag=="1")
        keep=np.isin(g,["normal","type 2 diabetes mellitus"])
        ptr=raw["indptr"][:]; parts=[]
        for a in range(0,len(d),2048):
            z=min(a+2048,len(d))
            if not keep[a:z].any(): continue
            lo,hi=int(ptr[a]),int(ptr[z])
            x=sparse.csr_matrix((raw["data"][lo:hi],raw["indices"][lo:hi],ptr[a:z+1]-lo),shape=(z-a,len(ids)))
            parts.append(x[keep[a:z]][:,use])
        X,good=transform(sparse.vstack(parts,format="csr"))
        d,g,k=d[keep],g[keep],np.array([int(s[1:]) for s in k[keep]])
        if len(np.unique(d))!=34: raise ValueError("unexpected ND/T2D donor count")
        return X,good,d,g,k,ids[use]

def splits(d,g,folds=FOLDS):
    rng=np.random.default_rng(SEED); groups={}
    for donor in sorted(set(d)):
        labels=np.unique(g[d==donor])
        if len(labels)!=1: raise ValueError("inconsistent donor diagnosis")
        groups.setdefault(labels[0],[]).append(donor)
    bins=[[] for _ in range(folds)]
    for label,donors in sorted(groups.items()):
        if len(donors)<folds: raise ValueError("insufficient donors")
        for i,z in enumerate(np.array_split(rng.permutation(donors),folds)):
            bins[i].extend(z.tolist())
    for held in bins:
        test=np.isin(d,held)
        yield np.flatnonzero(~test),np.flatnonzero(test)

def fit_models(X,d,y,train,good):
    rng=np.random.default_rng(SEED)
    sample=[]
    for donor in sorted(set(d[train])):
        for k in range(N_CLASSES):
            ix=train[(d[train]==donor)&(y[train]==k)&good[train]]
            if len(ix): sample.append(rng.choice(ix,min(200,len(ix)),replace=False))
    sample=np.concatenate(sample)
    if set(y[sample])!=set(range(N_CLASSES)): raise ValueError("missing training class")
    weights=np.zeros(len(sample))
    for k in range(N_CLASSES):
        donors=np.unique(d[sample][y[sample]==k])
        for donor in donors:
            m=(d[sample]==donor)&(y[sample]==k)
            weights[m]=1/(N_CLASSES*len(donors)*m.sum())
    # Class and donor-state balanced weights; no disease or outcome feature as predictor.
    cent=np.vstack([np.asarray(X[sample[y[sample]==k]].T @ weights[y[sample]==k]).ravel() for k in range(N_CLASSES)])
    cent=normalize(cent)
    model=SGDClassifier(loss="log_loss",alpha=0.001,random_state=SEED,max_iter=1000,tol=1e-4)
    model.fit(X[sample],y[sample],sample_weight=weights*len(sample))
    return cent,model

def score(y,p,d,g):
    w=np.array([1./np.sum(d==v) for v in np.unique(d)])
    lookup=dict(zip(np.unique(d),w)); w=np.array([lookup[v] for v in d])
    labels=list(range(N_CLASSES))
    f1=float(f1_score(y,p,labels=labels,average="macro",sample_weight=w,zero_division=0))
    rec=recall_score(y,p,labels=labels,average=None,sample_weight=w,zero_division=0)
    # Include unknowns in denominator. Never treat rejection as a known state.
    err=[]
    for v in np.unique(d):
        t=d==v
        err.append(np.mean(np.abs(np.bincount(y[t],minlength=N_CLASSES)/t.sum()-np.bincount(p[t][p[t]>=0],minlength=N_CLASSES)/t.sum())))
    return {"donor_weighted_macro_f1":f1,"min_state_recall":float(min(rec)),
            "donor_mean_state_fraction_mae":float(np.mean(err)),
            "unknown_fraction":float(np.average(p<0,weights=w)),
            "disease_group_macro_f1":{str(label):float(f1_score(y[g==label],p[g==label],labels=labels,average="macro",sample_weight=w[g==label],zero_division=0)) for label in np.unique(g)}}

def qualify(X,good,d,g,y):
    preds={key:np.full(len(y),-2,dtype=int) for key in ("majority","centroid","linear")}
    for train,test in splits(d,g):
        assert not set(d[train])&set(d[test])
        cent,model=fit_models(X,d,y,train,good)
        preds["majority"][test]=np.argmax(np.bincount(y[train],minlength=N_CLASSES))
        preds["centroid"][test]=np.argmax(X[test]@cent.T,axis=1)
        preds["linear"][test]=model.predict(X[test])
        for name in preds: preds[name][test[~good[test]]]=-1
    if any((p==-2).any() for p in preds.values()): raise ValueError("incomplete fold coverage")
    m={key:score(y,p,d,g) for key,p in preds.items()}
    q=m["linear"]
    passed=(q["donor_weighted_macro_f1"]>=.65 and q["min_state_recall"]>=.50
            and q["donor_mean_state_fraction_mae"]<=.06 and q["unknown_fraction"]<=.01
            and min(q["disease_group_macro_f1"].values())>=.55
            and q["donor_weighted_macro_f1"]>=m["majority"]["donor_weighted_macro_f1"]+.10)
    return {"metrics":m,"decision":"MAPPING_FEASIBILITY_PASS" if passed else "MAPPING_FEASIBILITY_NO_GO",
            "cells":len(y),"donors":len(np.unique(d)),"classification_features":X.shape[1],"folds":FOLDS,
            "limitations":["Labels were fitted in the published full discovery cohort.","No external labels or expression were examined.","Fixed-panel normalization; no outcome genes used as predictors.","Numerical cutoffs are qualification criteria, not biological proof."]}

def smoke():
    # Construct donor-disjoint repeated eight-state examples and an explicit zero row.
    d=np.repeat(np.array(["D"+str(i) for i in range(10)]),16)
    g=np.repeat(["normal"]*5+["type 2 diabetes mellitus"]*5,16)
    y=np.tile(np.repeat(np.arange(8),2),10)
    x=sparse.csr_matrix(np.eye(8)[y]*20)
    X,good=transform(x)
    assert good.all()
    seen=np.zeros(len(y),int)
    for tr,te in splits(d,g):
        assert not set(d[tr])&set(d[te]); seen[te]+=1
    assert np.all(seen==1)
    result=qualify(X,good,d,g,y)
    assert result["decision"]=="MAPPING_FEASIBILITY_PASS",result
    X,good=transform(sparse.csr_matrix([[0.,0.],[3.,4.]]))
    assert list(good)==[False,True] and X[0].nnz==0
    print("synthetic mapping smoke PASS")

def main():
    p=argparse.ArgumentParser();p.add_argument("--smoke",action="store_true");p.add_argument("--source",type=Path);a=p.parse_args()
    if a.smoke: smoke(); return
    X,good,d,g,y,ids=load_discovery(a.source)
    result=qualify(X,good,d,g,y)
    result["mapping_panel_sha256"]=hashlib.sha256("\n".join(ids).encode()).hexdigest()
    # Only technical qualification summary. No donor IDs, profiles, classifier weights or outcome metrics.
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
