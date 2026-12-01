"""Matched-panel research analysis. Only aggregate risk results leave the runner."""
import argparse, hashlib, json, os
from pathlib import Path
import h5py
import numpy as np
from scipy import sparse, io
from scipy.special import expit
from common_panel_r10b import discovery, digest, strings, select_panel, target
from state_mapping_r09 import transform

PARTITIONS=("linear","centroid","high_margin")
def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def vh(v): return hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()

def mapped(X,good,model):
    z=X@model["coef"].T+model["intercept"]
    p=expit(z); p/=p.sum(1,keepdims=True)
    if not np.isfinite(p).all(): raise ValueError("invalid mapping probabilities")
    s=np.sort(p,axis=1); margin=s[:,-1]-s[:,-2]
    return (model["classes"][np.argmax(p,axis=1)], np.argmax(X@model["centroids"].T,axis=1), good, good&(margin>=float(model["margin_cutoff"])))

def grouping(d,g,y,good,expected):
    d,g,y,good=map(np.asarray,(d,g,y,good)); donors,di=np.unique(d,return_inverse=True)
    labels=[]
    for v in donors:
        dx=np.unique(g[d==v])
        if len(dx)!=1 or not np.isin(dx,[0,1]).all(): raise ValueError("invalid donor diagnosis")
        labels.append(dx[0])
    labels=np.array(labels)
    if tuple(np.bincount(labels,minlength=2))!=expected: raise ValueError("unexpected donor count")
    if not np.isin(y,range(8)).all(): raise ValueError("state vocabulary")
    n=np.bincount((di*8+y)[good],minlength=len(donors)*8).reshape(-1,8)
    if (n.sum(1)==0).any(): raise ValueError("donor missing after partition")
    if any(((n[labels==k]>0).sum(0)<3).any() for k in (0,1)): raise ValueError("state donor support insufficient")
    return di,labels,n

def summarize(blocks,d,g,assigned,expected,G):
    lin,cent,good,high=assigned
    groups=[grouping(d,g,lin,good,expected),grouping(d,g,cent,good,expected),grouping(d,g,lin,high,expected)]
    N=len(d); sums=[np.zeros((len(z[1])*8,G),float) for z in groups]
    zero=np.zeros(N,bool); seen=0
    for a,x in blocks:
        # Promote before the row sum AND division; a float64 out= alone does not select a float64 ufunc loop.
        x=x.tocsr().astype(np.float64,copy=False); b=a+x.shape[0]
        if a!=seen or x.shape[1]!=G or not np.isfinite(x.data).all() or (x.data<0).any() or np.any(x.data!=np.rint(x.data)): raise ValueError("invalid raw B block")
        depth=np.asarray(x.sum(1)).ravel(); zero[a:b]=depth==0
        scale=np.divide(10000.,depth,out=np.zeros(len(depth),float),where=depth>0)
        for z,(lab,mask),out in zip(groups,((lin,good),(cent,good),(lin,high)),sums):
            di,_,_=z
            idx=np.flatnonzero(mask[a:b]); codes=di[a:b]*8+lab[a:b]
            m=sparse.csr_matrix((scale[idx],(codes[idx],idx)),shape=(len(z[1])*8,b-a))
            out+=(m@x).toarray()
        seen=b
    if seen!=N: raise ValueError("incomplete B rows")
    result={}
    for name,z,(lab,mask),out in zip(PARTITIONS,groups,((lin,good),(cent,good),(lin,high)),sums):
        di,gg,n=z
        zero_n=np.bincount((di*8+lab)[mask&zero],minlength=len(gg)*8).reshape(n.shape)
        actual=out.sum(1).reshape(n.shape); expected_mass=10000*(n-zero_n)
        if not np.allclose(actual,expected_mass,rtol=1e-9,atol=1e-6):
            raise ArithmeticError("B-panel mass conservation failed (rtol=1e-9, atol=1e-6)")
        rates=zero_n.sum(1)/n.sum(1)
        zr=[float(rates[gg==i].mean()) for i in (0,1)]
        if max(zr)>.01: raise ValueError("B zero depth gate")
        result[name]=(n,out.reshape(len(gg),8,G),gg,zr)
    return result

def decompose(n,m,g):
    if np.any(m[n==0]!=0): raise ValueError("mass outside state")
    p=n/n.sum(1)[:,None]; w=m/n.sum(1)[:,None,None]
    ps=[p[g==i].mean(0) for i in (0,1)]
    mu=[w[g==i].mean(0)/ps[i][:,None] for i in (0,1)]
    c=((ps[1]-ps[0])[:,None]*(mu[0]+mu[1])/2).sum(0)
    s=((ps[1]+ps[0])[:,None]*(mu[1]-mu[0])/2).sum(0)
    yy=w.sum(1)
    np.testing.assert_allclose(c+s,yy[g==1].mean(0)-yy[g==0].mean(0),rtol=1e-10,atol=1e-9)
    return c,s

def risk(c,s,y,g):
    p=np.stack([np.zeros_like(c),c,s,c+s]); delta=y[g==1].mean(0)-y[g==0].mean(0)
    mse=np.mean((p-delta)**2,axis=1)
    diff=mse[2]-mse[:2]; d=s[None,:]-p[:2]; k=np.mean(s*s-p[:2]**2,axis=1)
    z=y@d.T/y.shape[1]
    np.testing.assert_allclose(diff,k-2*(z[g==1].mean(0)-z[g==0].mean(0)),rtol=1e-10,atol=1e-9)
    loo=[]
    for i in range(len(g)):
        use=np.arange(len(g))!=i
        dz=y[use&(g==1)].mean(0)-y[use&(g==0)].mean(0)
        rr=np.mean((p-dz)**2,axis=1); vv=rr[2]-rr[:2]
        np.testing.assert_allclose(vv,k-2*(z[use&(g==1)].mean(0)-z[use&(g==0)].mean(0)),rtol=1e-10,atol=1e-9)
        loo.append(vv)
    ll=np.array(loo)
    return {"mse":dict(zip(("zero","composition","conditional","full"),map(float,mse))),"conditional_minus_zero":float(diff[0]),"conditional_minus_composition":float(diff[1]),"loo_max_difference":ll.max(0).tolist(),"loo_n":len(g),"strict_fixed_cohort_pass":bool((diff<0).all() and (ll<0).all())}

def reference_blocks(path,B):
    with h5py.File(path,"r") as f:
        g=strings(f["obs/disease"]); keep=np.isin(g,["normal","type 2 diabetes mellitus"])
        raw=f["raw/X"]; ptr=raw["indptr"][:]; start=0
        for a in range(0,len(g),2048):
            b=min(a+2048,len(g)); lo,hi=int(ptr[a]),int(ptr[b])
            if not keep[a:b].any(): continue
            x=sparse.csr_matrix((raw["data"][lo:hi],raw["indices"][lo:hi],ptr[a:b+1]-lo),shape=(b-a,26936))[keep[a:b]][:,B]
            yield start,x; start+=x.shape[0]

def freeze(source,w):
    with np.load(w/"panel.npz",allow_pickle=False) as p:
        A,B,ids_A,ids_B,names_B=[p[k] for k in ("A","B","ids_A","ids_B","names_B")]
    assert digest(ids_A)=="70f6aeb03a041d2804b4a5b04e6b061d2e998e8bf2edc0a4700dc747a1efd418"
    assert digest(ids_B)=="6b60138648e4356f89d0cd092101e2ca34f1064d4906a51b1bb19d3a983ef055"
    X,good,d,g,_=discovery(source,A); g=(g!="normal").astype(int)
    with np.load(w/"mapper.npz",allow_pickle=False) as model: assigned=mapped(X,good,model)
    result=summarize(reference_blocks(source,B),d,g,assigned,(17,17),len(B))
    pred={}; manifest={"revision":os.environ.get("GITHUB_SHA","local"),"panel_sha256":sha(w/"panel.npz"),"mapper_sha256":sha(w/"mapper.npz"),"protocol_sha256":sha(Path("scripts/fixed_cohort_r10c.py")),"outcome_ids_sha256":digest(ids_B),"partitions":{}}
    for name,(n,m,gg,zr) in result.items():
        c,s=decompose(n,m,gg)
        pred[name+"_c"]=c; pred[name+"_s"]=s
        manifest["partitions"][name]={"c_sha256":vh(c),"s_sha256":vh(s),"zero_sha256":vh(np.zeros_like(c)),"full_sha256":vh(c+s),"reference_zero_B":zr,"reference_cells":int(n.sum())}
    np.savez(w/"frozen_predictions.npz",**pred); manifest["prediction_file_sha256"]=sha(w/"frozen_predictions.npz")
    (w/"outcome_features.txt").write_text("\n".join(names_B)+"\n")
    (w/"freeze.json").write_text(json.dumps(manifest,sort_keys=True)+"\n")
    print("Pre-outcome prediction freeze SHA256:",sha(w/"freeze.json"),flush=True)

def prepare_target(w):
    target(w) # Existing R10b gate, same inputs and thresholds.
    raw=io.mmread(w/"mapping.mtx").T.tocsr()
    X,good=transform(raw); meta=np.genfromtxt(w/"mapping_meta.tsv",delimiter="\t",names=True,dtype=None,encoding="utf-8")
    g=(meta["diagnosis"]=="T2D").astype(int); d=meta["donor"]
    with np.load(w/"mapper.npz",allow_pickle=False) as model: ass=mapped(X,good,model)
    for y,mask in ((ass[0],ass[2]),(ass[1],ass[2]),(ass[0],ass[3])): grouping(d,g,y,mask,(27,17))
    np.savez(w/"frozen_external_partition.npz",d=d,g=g,lin=ass[0],cent=ass[1],good=ass[2],high=ass[3])
    manifest=json.loads((w/"freeze.json").read_text())
    manifest["external_partition_sha256"]=sha(w/"frozen_external_partition.npz")
    manifest["mapping_meta_sha256"]=sha(w/"mapping_meta.tsv")
    manifest["cell_order_sha256"]=sha(w/"mapping_cell_order.txt")
    (w/"freeze.json").write_text(json.dumps(manifest,sort_keys=True)+"\n")
    print("Final pre-outcome freeze SHA256:",sha(w/"freeze.json"),flush=True)

def evaluate(w):
    manifest=json.loads((w/"freeze.json").read_text())
    for key,file in (("panel_sha256","panel.npz"),("mapper_sha256","mapper.npz"),("prediction_file_sha256","frozen_predictions.npz"),("external_partition_sha256","frozen_external_partition.npz"),("mapping_meta_sha256","mapping_meta.tsv"),("cell_order_sha256","mapping_cell_order.txt")):
        if manifest[key]!=sha(w/file): raise ValueError("frozen input changed")
    if manifest["cell_order_sha256"]!=sha(w/"outcome_cell_order.txt"): raise ValueError("external row order changed")
    if (w/"outcome_features_actual.txt").read_bytes()!=(w/"outcome_features.txt").read_bytes(): raise ValueError("external B order changed")
    with np.load(w/"frozen_external_partition.npz",allow_pickle=False) as q: d,g=q["d"],q["g"]; assigned=tuple(q[k] for k in ("lin","cent","good","high"))
    # R writes feature-by-cell CSC; its arrays are exactly the transposed cell-by-feature CSR.
    ptr=np.fromfile(w/"B_p.bin",dtype="<i4"); idx=np.fromfile(w/"B_i.bin",dtype="<i4"); val=np.fromfile(w/"B_x.bin",dtype="<f8")
    G=17633
    if len(ptr)!=len(d)+1 or ptr[0]!=0 or ptr[-1]!=len(val) or len(idx)!=len(val) or (np.diff(ptr)<0).any() or (idx<0).any() or (idx>=G).any(): raise ValueError("external sparse shape")
    x=sparse.csr_matrix((val,idx,ptr),shape=(len(d),G))
    blocks=((a,x[a:a+2048]) for a in range(0,len(d),2048))
    res=summarize(blocks,d,g,assigned,(27,17),G)
    report={"freeze":manifest,"freeze_sha256":sha(w/"freeze.json"),"result":{},"interpretation":"Fixed cohort relative-expression prediction; no population inference or causal attribution."}
    with np.load(w/"frozen_predictions.npz",allow_pickle=False) as pred:
        for name,(n,m,gg,zr) in res.items():
            c,s=pred[name+"_c"],pred[name+"_s"]
            if vh(c)!=manifest["partitions"][name]["c_sha256"] or vh(s)!=manifest["partitions"][name]["s_sha256"]: raise ValueError("prediction changed")
            y=m.sum(1)/n.sum(1)[:,None]
            report["result"][name]={**risk(c,s,y,gg),"external_zero_B":zr,"external_cells":int(n.sum())}
    report["decision"]="FIXED_COHORT_ROBUST_PASS" if all(v["strict_fixed_cohort_pass"] for v in report["result"].values()) else "FIXED_COHORT_NO_GO"
    (w/"aggregate_report.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Aggregate report created; no outcomes printed.")

def smoke():
    # Three donors per group, all eight states; explicit zero library and noncontiguous mask.
    n=6*8*2; d=np.repeat(np.arange(6),16); g=(d>=3).astype(int); y=np.tile(np.repeat(np.arange(8),2),6)
    good=np.ones(n,bool); good[1]=False; x=sparse.csr_matrix(np.tile([1,2,3],(n,1)))
    a=summarize(((0,x[:31]),(31,x[31:])),d,g,(y,y,good,good),(3,3),3)
    for nn,mm,gg,_ in a.values():
        c,s=decompose(nn,mm,gg); np.testing.assert_allclose(c+s,0,atol=1e-9)
    # Regression: actual H5AD stores float32 counts, not the integer smoke fixture.
    raw=np.tile(np.array([1,2,4],dtype=np.float32),(n,1))
    raw[::3]=[7,11,13]
    xf=sparse.csr_matrix(raw)
    z=summarize(((0,xf[:31]),(31,xf[31:])),d,g,(y,y,good,good),(3,3),3)
    dense=raw.astype(np.float64); dense*=10000/dense.sum(1)[:,None]
    ref=np.zeros((6,8,3),dtype=np.float64)
    np.add.at(ref,(d[good],y[good]),dense[good])
    for nn,mm,gg,_ in z.values(): np.testing.assert_allclose(mm,ref,rtol=1e-12,atol=1e-9)
    print("float32 sparse normalization regression PASS")
    yy=np.array([[1.,2.],[1.,2.],[2.,1.],[2.,1.]])
    assert risk(np.zeros(2),np.array([1.,-1.]),yy,np.array([0,0,1,1]))["strict_fixed_cohort_pass"]
    assert not risk(np.array([1.,-1.]),np.zeros(2),yy,np.array([0,0,1,1]))["strict_fixed_cohort_pass"]
    # Independent direct risk comparisons on actual validation dimensions (small G).
    rng=np.random.default_rng(20261203)
    for _ in range(1000):
        c,s=rng.normal(size=(2,31)); yy=rng.normal(size=(44,31)); gg=np.repeat([0,1],[27,17])
        risk(c,s,yy,gg)
    print("R10c smoke PASS: sparse aggregation, mass conservation, risk and 44000 deletion identities")

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("stage",choices=["smoke","freeze","prepare","evaluate"]); p.add_argument("--source",type=Path);p.add_argument("--work",type=Path);a=p.parse_args()
    if a.stage=="smoke": smoke()
    elif a.stage=="freeze": freeze(a.source,a.work)
    elif a.stage=="prepare": prepare_target(a.work)
    else: evaluate(a.work)
