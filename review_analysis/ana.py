import numpy as np,json,flights as A
TH=3.;L3,LW,LR=6.,2.,3.;ONS=60
def load(ov,s):
    z=np.load(A.path(ov,s));return json.loads(str(z['meta']))['m'],{k:z[k] for k in z.files if k!='meta'}
def recent(F,W):
    """at c: any flag in cycles c-W..c-1 (W=None: ever before)"""
    C=len(F);cs=np.concatenate([np.zeros((1,)+F.shape[1:],int),np.cumsum(F,0)])
    c=np.arange(C);lo=np.zeros(C,int) if W is None else np.maximum(c-W,0)
    return (cs[c]-cs[lo])>0
def declare(soft,tp,wf,wr,rule):
    """rule 'old' or ('new',W). returns declaration cycle [obs,subj], -1 if none"""
    if rule=='old':
        E=np.cumsum(soft+L3*tp+LW*wf+LR*wr,0);ok=E>TH;ok=ok[1:]&ok[:-1];off=1
    else:
        F=tp|wf|wr;g=F&recent(F,rule[1])
        E=np.cumsum(soft+g*(L3*tp+LW*wf+LR*wr),0);ok=E>TH;off=0
    d=np.where(ok.any(0),ok.argmax(0)+off,-1);np.fill_diagonal(d,-1);return d
def metrics(d,att,vic):
    n=len(d);ob=[i for i in range(n) if i!=att];da=d[ob,att];det=da>=0
    sub=d[np.ix_(ob,ob)];v=d[list(vic),att];by=[i for i in ob if i not in set(vic)]
    lat=[x-ONS for x in da if x>=ONS];lv=[x-ONS for x in v if x>=ONS];lb=[x-ONS for x in d[by,att] if x>=ONS]
    mu=(sub>=0)&(sub.T>=0)
    f=lambda a:float(np.mean(a)) if len(a) else np.nan
    return dict(cov=det.mean(),vcov=(v>=0).mean(),bcov=f(d[by,att]>=0),fp=int((sub>=0).sum()),fprate=(sub>=0).sum()/((n-1)*(n-2)),lat=f(lat),vlat=f(lv),blat=f(lb),mutual=int(mu.sum()//2),pre=int(((da>=0)&(da<ONS)).sum()))
def witness(r,rng,M=1,agg='mean',model='dep',lie=0.,avail=.7,sig=.5):
    """witness flags. model 'indep' = true distance+noise (published), 'dep' = Eq.(1): witness inherits attacker's bias on its own link.
    lie: offset the attacker adds when IT is a witness of an honest pair."""
    T,R,a=r['true'],r['rep'],int(r['attacker']);C,n,_=T.shape;b=R-T
    wf=np.zeros((C,n,n),bool);wr=wf.copy()
    for i in range(n):
        for j in range(i+1,n):
            o=np.array([k for k in range(n) if k not in(i,j)])
            m=min(M,len(o));sel=o[np.argsort(rng.random((C,len(o))),1)[:,:m]]
            av=rng.random((C,m))<avail;e=T[:,i,j][:,None]+rng.normal(0,sig,(C,m))
            if model=='dep' and a in(i,j): e=e+b[np.arange(C)[:,None],a,sel]
            if lie and a not in(i,j): e=e+lie*(sel==a)
            e=np.where(av,e,np.nan);cnt=av.sum(1);has=cnt>=1
            x=np.full(C,np.nan)
            if has.any(): x[has]=np.nanmean(e[has],1)
            res=np.abs(R[:,i,j]-x);f=has&(np.nan_to_num(res)>2.5)
            cw=0.;g=np.zeros(C,bool);fl=False
            for c in range(C):
                if has[c]: cw=max(0.,cw+res[c]-.7);fl=cw>4.;g[c]=fl
                elif c: g[c]=abs(R[c,i,j]-R[c-1,i,j])>1.05
            wf[:,i,j]=wf[:,j,i]=f;wr[:,i,j]=wr[:,j,i]=g
    return wf,wr
def ci(v):
    v=np.array([x for x in v if x is not None and not np.isnan(x)],float)
    return (np.nan,np.nan) if len(v)==0 else (v.mean(),1.96*v.std(ddof=1)/len(v)**.5 if len(v)>1 else np.nan)
