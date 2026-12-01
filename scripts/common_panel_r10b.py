"""Pre-outcome cross-cohort qualification. Never read HPAP outcome-gene values."""
import argparse, hashlib, json, collections
from pathlib import Path
import h5py
import numpy as np
from scipy import sparse, io
from state_mapping_r09 import SOURCE_SHA, strings, transform, qualify, fit_models, splits, SEED

def digest(x):
    return hashlib.sha256("\n".join(x).encode()).hexdigest()

def panels(ids,names,flags,external):
    ids,names,flags,external=map(np.asarray,(ids,names,flags,external))
    if not (len(ids)==len(names)==len(flags)) or len(set(ids))!=len(ids): raise ValueError("reference gene schema")
    a=collections.Counter(names); b=collections.Counter(external)
    mask=np.array([bool(n.strip()) and a[n]==1 and b[n]==1 for n in names])
    A=np.flatnonzero(mask&(flags=="1")); B=np.flatnonzero(mask&(flags=="0"))
    assert not set(names[A])&set(names[B])
    return A,B

def read_schema(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=SOURCE_SHA: raise ValueError("reference digest")
    with h5py.File(path,"r") as f:
        v=f["var"]; rv=f["raw/var"]
        ids=strings(v[v.attrs["_index"]]); names=strings(v["feature_name"]); flags=strings(v["vst.variable"])
        if len(ids)!=26936 or set(flags)!={"0","1"} or (flags=="1").sum()!=1989 or not np.array_equal(ids,strings(rv[rv.attrs["_index"]])): raise ValueError("reference feature metadata")
        return ids,names,flags

def discovery(path,A):
    with h5py.File(path,"r") as f:
        obs=f["obs"]; d,g,k=[strings(obs[n]) for n in ("Islet","disease","Clusters")]
        keep=np.isin(g,["normal","type 2 diabetes mellitus"])
        raw=f["raw/X"]; ptr=raw["indptr"][:]; shape=tuple(raw.attrs["shape"])
        if shape!=(99029,26936) or raw.attrs["encoding-type"] not in ("csr_matrix",b"csr_matrix"): raise ValueError("raw schema")
        parts=[]
        for a in range(0,len(d),2048):
            z=min(a+2048,len(d))
            if not keep[a:z].any(): continue
            lo,hi=int(ptr[a]),int(ptr[z])
            x=sparse.csr_matrix((raw["data"][lo:hi],raw["indices"][lo:hi],ptr[a:z+1]-lo),shape=(z-a,shape[1]))
            parts.append(x[keep[a:z]][:,A])
        X,good=transform(sparse.vstack(parts,format="csr"))
        d,g,y=d[keep],g[keep],np.array([int(t[1:]) for t in k[keep]])
        if len(set(d))!=34 or len(y)!=63350 or set(y)!=set(range(8)): raise ValueError("reference cohort")
        return X,good,d,g,y

def select_panel(path,work):
    ids,names,flags=read_schema(path)
    external=np.array((work/"external_features.txt").read_text().splitlines())
    A,B=panels(ids,names,flags,external)
    report={"mapping_genes":len(A),"outcome_genes":len(B),"mapping_coverage":len(A)/1989,"outcome_coverage":len(B)/24947,"mapping_ids_sha256":digest(ids[A]),"outcome_ids_sha256":digest(ids[B]),"rule":"exact case-sensitive unique feature name match; no aliases or zero fill"}
    print(json.dumps(report),flush=True)
    if len(A)<.8*1989 or len(B)<.6*24947: raise ValueError("common panel gate failed")
    np.savez(work/"panel.npz",A=A,B=B,ids_A=ids[A],ids_B=ids[B],names_A=names[A],names_B=names[B])
    (work/"mapping_features.txt").write_text("\n".join(names[A])+"\n")
    X,good,d,g,y=discovery(path,A)
    result=qualify(X,good,d,g,y)
    print(json.dumps(result,indent=2),flush=True)
    if result["decision"]!="MAPPING_FEASIBILITY_PASS": raise ValueError("common discovery mapping failed")
    # Derive margin threshold using only out-of-fold reference predictions.
    margin=np.zeros(len(y))
    for tr,te in splits(d,g):
        _,model=fit_models(X,d,y,tr,good)
        p=np.sort(model.predict_proba(X[te]),axis=1)
        margin[te]=p[:,-1]-p[:,-2]
    cutoff=float(np.quantile(margin[good],.05))
    cent,model=fit_models(X,d,y,np.arange(len(y)),good)
    np.savez(work/"mapper.npz",coef=model.coef_,intercept=model.intercept_,classes=model.classes_,centroids=cent,margin_cutoff=cutoff)
    # No public model/weights/artifact export.
    print(json.dumps({"reference_margin_q05":cutoff,"mapping_model_frozen_sha256":hashlib.sha256((work/"mapper.npz").read_bytes()).hexdigest()}))

def target(work):
    raw=io.mmread(work/"mapping.mtx").T.tocsr()
    names=(work/"mapping_features.txt").read_text().splitlines()
    actual=(work/"mapping_features_actual.txt").read_text().splitlines()
    meta=np.genfromtxt(work/"mapping_meta.tsv",delimiter="\t",names=True,dtype=None,encoding="utf-8")
    if names!=actual or raw.shape!=(len(meta),len(names)): raise ValueError("external alignment")
    X,good=transform(raw)
    with np.load(work/"mapper.npz",allow_pickle=False) as f:
        # SGDClassifier multiclass predict_proba uses normalized one-vs-rest sigmoid.
        from scipy.special import expit
        z=X@f["coef"].T+f["intercept"]
        p=expit(z); p/=p.sum(1,keepdims=True)
        s=np.sort(p,axis=1); margin=s[:,-1]-s[:,-2]
        pred=f["classes"][np.argmax(p,axis=1)]
        cp=np.argmax(X@f["centroids"].T,axis=1)
        reject=(~good)|(margin<float(f["margin_cutoff"]))
    donors=np.unique(meta["donor"])
    if len(donors)!=44 or len(meta)!=25015: raise ValueError("external dimensions")
    rows=[]
    for label,n in [("ND",27),("T2D",17)]:
        ds=np.unique(meta["donor"][meta["diagnosis"]==label])
        if len(ds)!=n: raise ValueError("external donor group")
        m=[meta["donor"]==d for d in ds]
        rows.append({"group":label,"donors":n,"zero_panel_fraction":float(np.mean([np.mean(~good[t]) for t in m])),"low_margin_fraction":float(np.mean([np.mean(reject[t]) for t in m])),"mapper_disagreement":float(np.mean([np.mean(pred[t]!=cp[t]) for t in m])),"states_with_3_donors":int(sum(sum(np.any((pred[t]==k)&~reject[t]) for t in m)>=3 for k in range(8)))})
    ok=all(z["zero_panel_fraction"]<=.01 and z["low_margin_fraction"]<=.25 and z["mapper_disagreement"]<=.35 and z["states_with_3_donors"]==8 for z in rows)
    print(json.dumps({"decision":"TRANSFER_SUPPORT_PASS" if ok else "TRANSFER_SUPPORT_NO_GO","group_diagnostics":rows,"limitations":"Operational reference-label support only, not external classification accuracy. No HPAP outcome expression accessed."},indent=2))
    if not ok: raise ValueError("transfer support gate failed")

def smoke():
    A,B=panels(["e1","e2","e3","e4","e5"],["A","B","B","C","D"],["1","0","1","0","0"],["A","B","C","C","D"])
    assert list(A)==[0] and list(B)==[4]
    from state_mapping_r09 import smoke as r09_smoke
    r09_smoke()
    print("common-panel ambiguity regression PASS")

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("stage",choices=["smoke","reference","target"]); p.add_argument("--source",type=Path);p.add_argument("--work",type=Path);a=p.parse_args()
    if a.stage=="smoke": smoke()
    elif a.stage=="reference": select_panel(a.source,a.work)
    else: target(a.work)
