"""Layer 2 attribution alone: does the attacker get the largest leave-one-out score? Paper formation (N=15), 5 cm noise, 3 falsified links."""
import sys;sys.path.insert(0,__import__('os').environ['RFS_SIM']+'/review_analysis')
import fast,numpy as np
from numba import njit
from fast import _dist,_cmds
from multiprocessing import Pool
@njit
def fit(D,delta,mode):
    n=D.shape[0];P=_cmds(D)
    if mode>0:
      for _ in range(3):
        d=_dist(P);W=np.zeros((n,n))
        for a in range(n):
            for b in range(n):
                r=abs(D[a,b]-d[a,b])
                if a!=b and r<=delta: W[a,b]=(1-(r/delta)**2)**2
        V=-W.copy()
        for a in range(n): V[a,a]=W[a].sum()
        Vp=np.linalg.pinv(V)
        for _ in range(12):
            d=_dist(P);B=np.zeros((n,n))
            for a in range(n):
                for b in range(n):
                    if d[a,b]>1e-9: B[a,b]=-W[a,b]*D[a,b]/d[a,b]
                B[a,a]=0.;B[a,a]=-B[a].sum()
            P=np.ascontiguousarray(Vp@B@P)
    d=_dist(P);s=0.
    for a in range(n):
        for b in range(a+1,n):
            r=abs(D[a,b]-d[a,b])
            if mode==0: s+=r*r
            elif mode==1: s+=((1-(r/delta)**2)**2*r*r if r<=delta else 0.)
            elif mode==2: s+=(r*r if r<=delta else delta*r)
            else: s+=delta**2/6*(1-(1-(r/delta)**2)**3 if r<=delta else 1.)
    return s
@njit
def loo(D,delta,mode):
    n=D.shape[0];s=fit(D,delta,mode);o=np.zeros(n)
    for m in range(n):
        ix=np.array([k for k in range(n) if k!=m]);A=np.zeros((n-1,n-1))
        for a in range(n-1):
            for b in range(n-1): A[a,b]=D[ix[a],ix[b]]
        o[m]=s-fit(A,delta,mode)
    return o
P0=fast.S.generate_formation(15,6.0)
def job(a):
    mode,delta,b,h=a;ok=[]
    for s in range(200):
        rng=np.random.default_rng(s);T=np.linalg.norm(P0[:,None]-P0[None],axis=2);N=np.triu(rng.normal(0,.05,(15,15)),1);D=T+N+N.T;np.fill_diagonal(D,0)
        v=rng.choice([i for i in range(15) if i!=1],3,replace=False)
        for j in v: D[1,j]+=b;D[j,1]+=b
        if h>50: ok.append(int(np.argmax(loo(D,delta,mode))==1));continue
        r=[]
        for k in range(15):
            if k==1 or T[k,1]>=h: continue
            ix=np.array([j for j in range(15) if T[k,j]<h])
            if len(ix)<5 or not any(j in ix for j in v): continue
            r.append(int(ix[np.argmax(loo(D[np.ix_(ix,ix)].copy(),delta,mode))]==1))
        if r: ok.append(np.mean(r))
    return a,np.mean(ok),1.96*np.std(ok)/len(ok)**.5
if __name__=='__main__':
    J=[(m,.3,b,h) for h in(99.,12.) for m in(0,1,2,3) for b in(.25,.5,1.,2.,3.)]+[(2,d,b,99.) for d in(.15,.6,1.2) for b in(.25,.5,1.,2.,3.)]
    with Pool(2) as p:
        for a,m,c in p.imap(job,J): print(a,'%.3f +- %.3f'%(m,c),flush=True)
