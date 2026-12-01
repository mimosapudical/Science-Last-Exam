"""Input-only, donor/label summaries of a public H5AD. No scientific outcome selection."""
import argparse
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
from scipy.sparse import csr_matrix

def strings(node):
    if isinstance(node,h5py.Group):
        cat=strings(node["categories"])
        return np.asarray([cat[i] if i>=0 else "" for i in node["codes"][:]],dtype=str)
    return np.asarray([v.decode() if isinstance(v,bytes) else str(v) for v in node[:]],dtype=str)

def extract(path,donor_key="Islet",disease_key="disease",state_key="Clusters",batch_size=2048,expected=(99029,48,8)):
    with h5py.File(path,"r") as f:
        obs=f["obs"]; d,g,k=(strings(obs[x]) for x in (donor_key,disease_key,state_key))
        if not(len(d)==len(g)==len(k)==expected[0]): raise ValueError("metadata row mismatch")
        if any(np.any(np.char.strip(a)=="") for a in (d,g,k)): raise ValueError("missing labels")
        donors,di=np.unique(d,return_inverse=True); states,ki=np.unique(k,return_inverse=True)
        D,K=len(donors),len(states)
        if (D,K)!=expected[1:]: raise ValueError("unexpected donor/state cardinality")
        disease=[]
        for i in range(D):
            labels=np.unique(g[di==i])
            if len(labels)!=1: raise ValueError("inconsistent donor disease")
            disease.append(labels[0])
        raw=f["raw/X"]; var=f["raw/var"]
        if raw.attrs.get("encoding-type") not in ("csr_matrix",b"csr_matrix"): raise ValueError("raw CSR required")
        feature_ids=strings(var[var.attrs["_index"]])
        names=strings(var["feature_name"]) if "feature_name" in var else feature_ids
        N,G=len(d),len(feature_ids)
        if len(set(feature_ids))!=G or tuple(raw.attrs["shape"])!=(N,G): raise ValueError("feature/shape mismatch")
        idx=di*K+ki; n=np.bincount(idx,minlength=D*K); sums=np.zeros((D*K,G),float)
        ptr=raw["indptr"][:]
        for a in range(0,N,batch_size):
            b=min(a+batch_size,N); lo,hi=int(ptr[a]),int(ptr[b])
            vals=raw["data"][lo:hi]; cols=raw["indices"][lo:hi]
            if not np.isfinite(vals).all() or (vals<0).any() or not np.all(vals==np.rint(vals)): raise ValueError("raw counts required")
            x=csr_matrix((vals.astype(float),cols,ptr[a:b+1]-lo),shape=(b-a,G))
            lib=np.asarray(x.sum(1)).ravel()
            if (lib<=0).any(): raise ValueError("zero raw library")
            m=csr_matrix((10000/lib,(idx[a:b],np.arange(b-a))),shape=(D*K,b-a))
            sums+=(m@x).toarray()
        if not np.allclose(sums.sum(1),10000*n,rtol=1e-9,atol=1e-6): raise ArithmeticError("normalization mass mismatch")
        v=f["var"]; v_ids=strings(v[v.attrs["_index"]])
        flags=strings(v["vst.variable"]) if "vst.variable" in v else np.array([],dtype=str)
        return dict(donors=donors,diseases=np.array(disease),states=states,feature_ids=feature_ids,feature_names=names,counts=n.reshape(D,K),sums=sums.reshape(D,K,G),vst_feature_ids=v_ids,vst_variable=flags)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("source",type=Path); p.add_argument("output",type=Path); a=p.parse_args()
    if a.output.exists(): raise ValueError("fresh output required")
    with a.source.open("rb") as f: sha=hashlib.file_digest(f,"sha256").hexdigest()
    if sha!="c0d7e00dc1bf91fb7682413730f7b6cec43dfb5a5d977c7bc3b517197adda39a": raise ValueError("unexpected input hash")
    z=extract(a.source)
    np.savez_compressed(a.output,**z)
    print("input-only summary created; no expression values logged")
if __name__=="__main__": main()
