"""Compiled Layer 2 (same algorithm as detection.robust_leave_one_out_scores: Tukey fit, Huber score) + recorder."""
import os,sys,tempfile
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ.setdefault(k,"1")
os.environ.setdefault("RFS_EVAL_OUT",os.path.join(tempfile.gettempdir(),"rfs_eval")); os.environ.setdefault("NUMBA_NUM_THREADS","1")
sys.path.insert(0,ROOT)
import numpy as np
from numba import njit
@njit(cache=True)
def _dist(P):
    n=P.shape[0];d=np.zeros((n,n))
    for a in range(n):
        for b in range(n): d[a,b]=np.sqrt((P[a,0]-P[b,0])**2+(P[a,1]-P[b,1])**2)
    return d
@njit(cache=True)
def _cmds(D):
    n=D.shape[0];D2=D**2;J=np.eye(n)-np.ones((n,n))/n
    B=-0.5*(J@D2@J);w,v=np.linalg.eigh(B);X=np.zeros((n,2))
    for c in range(2): X[:,c]=v[:,n-1-c]*np.sqrt(max(w[n-1-c],0.0))
    return X
@njit(cache=True)
def _fit(D,Q,delta):
    n=D.shape[0];P=_cmds(D)
    for _ in range(3):
        d=_dist(P);W=np.zeros((n,n))
        for a in range(n):
            for b in range(n):
                r=abs(D[a,b]-d[a,b])
                if a!=b and r<=delta: W[a,b]=(1-(r/delta)**2)**2*Q[a,b]
        V=-W.copy()
        for a in range(n): V[a,a]=W[a].sum()
        Vp=np.linalg.pinv(V)
        for _ in range(12):
            d=_dist(P);B=np.zeros((n,n))
            for a in range(n):
                for b in range(n):
                    if d[a,b]>1e-9: B[a,b]=-W[a,b]*D[a,b]/d[a,b]
                B[a,a]=0.0;B[a,a]=-B[a].sum()
            P=np.ascontiguousarray(Vp@B@P)
    d=_dist(P);s=0.0
    for a in range(n):
        for b in range(a+1,n):
            r=abs(D[a,b]-d[a,b]);w=1.0 if r<=delta else delta/max(r,1e-9)
            s+=w*Q[a,b]*r*r
    return s
@njit(cache=True)
def _loo(D,Q,delta):
    n=D.shape[0];s=_fit(D,Q,delta);out=np.zeros(n)
    if n-1<4: return out
    for m in range(n):
        ix=np.array([k for k in range(n) if k!=m]);A=np.zeros((n-1,n-1));B=np.zeros((n-1,n-1))
        for a in range(n-1):
            for b in range(n-1): A[a,b]=D[ix[a],ix[b]];B[a,b]=Q[ix[a],ix[b]]
        out[m]=s-_fit(A,B,delta)
    return out
import detection,simulate as S,evaluate as E
_orig=detection.robust_leave_one_out_scores
def fast_loo(D,loss_fn="huber",prior_weights=None,huber_delta=0.3,score_loss_fn="huber"):
    assert loss_fn=="tukey" and score_loss_fn=="huber"
    return _loo(np.ascontiguousarray(D),np.ones_like(D) if prior_weights is None else np.ascontiguousarray(prior_weights),huber_delta)
S.robust_leave_one_out_scores=fast_loo
REC={}
class Rec(S.EvidenceTracker):
    def __init__(s,n,**k):
        super().__init__(n,**k); s.me=REC['cnt'];REC['cnt']+=1
    def accumulate(s,j,layer1_alarm,delta_j,layer3_flag,layer1_level=0.,swarm_avg_level=None,layer3_witness_flag=False,layer3_witness_residual_flag=False):
        c=len(REC['true'])-1
        d=min(max(delta_j,0.),s.delta_cap)
        base=s.lambda1*float(layer1_alarm)+s.lambda2*d+s.kappa_cooccurrence*max(layer1_level-s.cooc_level_floor,0.)*d+s.lambda_agg*s._agg_excess*s._agg_share.get(j,0.)
        REC['soft'][c,s.me,j]=base;REC['tp'][c,s.me,j]=layer3_flag;REC['wf'][c,s.me,j]=layer3_witness_flag;REC['wr'][c,s.me,j]=layer3_witness_residual_flag
        super().accumulate(j,layer1_alarm,delta_j,layer3_flag,layer1_level,swarm_avg_level,layer3_witness_flag,layer3_witness_residual_flag)
S.EvidenceTracker=Rec
_RC=S.RangingCycle
class RC(_RC):
    def __init__(s,swarm,*a,**k):
        super().__init__(swarm,*a,**k); n=swarm.n
        t=np.zeros((n,n));r=np.zeros((n,n))
        for (i,j),v in s.true_dist.items(): t[i,j]=t[j,i]=v;r[i,j]=r[j,i]=s.reported_dist[(i,j)]
        REC['true'].append(t);REC['rep'].append(r)
S.RangingCycle=RC
def record(seed,cycles=250,**ov):
    n=ov.get('N',15);REC.clear();REC.update(cnt=0,true=[],rep=[],soft=np.zeros((cycles,n,n)),tp=np.zeros((cycles,n,n),bool),wf=np.zeros((cycles,n,n),bool),wr=np.zeros((cycles,n,n),bool))
    m=E.run_one(seed,cycles=cycles,**ov)
    return m,dict(soft=REC['soft'],tp=REC['tp'],wf=REC['wf'],wr=REC['wr'],true=np.array(REC['true']),rep=np.array(REC['rep']),victims=np.array(S.VICTIMS),attacker=S.ATTACKER)
