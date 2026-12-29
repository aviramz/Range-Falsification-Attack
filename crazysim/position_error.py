"""Relative position error of the least-squares geometry obtained from the reported ranges of each cycle, formation error and separation."""
import os,glob,json,numpy as np
from multiprocessing import Pool
import replay_variants as T
def rng(D):
    n=len(D);J=np.eye(n)-1/n;w,v=np.linalg.eigh(-.5*J@D**2@J);X=v[:,-2:]*np.sqrt(np.maximum(w[-2:],1e-9))
    iu,ju=np.triu_indices(n,1);d=D[iu,ju]
    for _ in range(30):                              # Gauss-Newton on ranges
        e=X[iu]-X[ju];r=np.linalg.norm(e,axis=1);J2=np.zeros((len(d),2*n));k=np.arange(len(d));u=e/r[:,None]
        for a in(0,1): J2[k,2*iu+a]=u[:,a];J2[k,2*ju+a]=-u[:,a]
        s=np.linalg.lstsq(J2,d-r,rcond=None)[0].reshape(n,2);X=X+s
        if abs(s).max()<1e-6: break
    return X
def align(X,Y,m):
    a,b=X[m].mean(0),Y[m].mean(0);U,_,Vt=np.linalg.svd((X[m]-a).T@(Y[m]-b));return (X-a)@(U@Vt)+b
def go(run):
    tx,rx,wit,ac,_=T.load(run);n=1+max(e['node'] for e in tx.values());att=ac['attacker'];on=ac['onset_s']
    cy=T.build_cycles(tx,rx,wit,n);tr=T.load_traj(run,n);h=np.array([i!=att for i in range(n)]);out=[]
    for c in cy:
        t=c['t0']
        if t<10: continue
        D=np.full((n,n),np.nan);np.fill_diagonal(D,0)
        for f in c['reports'].values():
            s,r,_=T.parse_report(f['bytes'])
            for p,d in r.items(): D[s,p]=D[p,s]=d
        if np.isnan(D).any(): continue
        P,_=tr(t);X=align(rng(D),P,h);e=np.linalg.norm(X-P,axis=1)
        dt=np.linalg.norm(P[:,None]-P[None],axis=2)
        # relative vectors attacker - honest drone, and honest - honest, in the aligned frame
        out.append((t-on,e[att],*e[h]))
    return run,out,att,on
if __name__=='__main__':
    with Pool(1) as p: R=p.map(go,sorted(glob.glob('n*_seed*')),chunksize=1)
    json.dump(R,open('nav.json','w'))
    for N in('n6','n12'):
        for nm,lo,hi in(('before',-99,0),('0-10 s',0,10),('10-20 s',10,20),('after 20 s',20,99)):
            a=[];h=[]
            for run,o,_,_ in R:
                if run.startswith(N+'_'):
                    for x in o:
                        if lo<=x[0]<hi: a.append(x[1]);h+=x[2:]
            f=lambda v:'rmse %.2f p95 %.2f p99 %.2f'%(np.sqrt(np.mean(np.square(v))),*np.percentile(v,[95,99])) if v else '-'
            print(N,nm,'cycles',len(a),'attacker',f(a),'| honest',f(h),flush=True)
        # cycles used vs total
