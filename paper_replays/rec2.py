"""Component recorder: same flights as the paper, evidence split by term, plus aggregate term over in-range links only."""
import sys; sys.path.insert(0,__import__('os').environ['RFS_SIM']+'/review_analysis')
import fast,os,json,hashlib,time,numpy as np
from fast import S,E,REC
import detection
Base=detection.EvidenceTracker
OUT=__import__('os').environ.get('RFS_REC2','rec2')
class R2(Base):
    def __init__(s,n,**k):
        super().__init__(n,**k); s.me=REC['cnt'];REC['cnt']+=1; s.sub=Base(n,**k)
    def begin_cycle(s,avg,lv):
        super().begin_cycle(avg,lv)
        t=REC['true'][-1][s.me]; l={j:v for j,v in lv.items() if t[j]<S.HEARING_RANGE_M}
        s.sub.begin_cycle(float(np.mean(list(l.values()))) if l else 0.,l)
    def accumulate(s,j,layer1_alarm,delta_j,layer3_flag,layer1_level=0.,swarm_avg_level=None,layer3_witness_flag=False,layer3_witness_residual_flag=False):
        c=len(REC['true'])-1;m=s.me
        REC['l1'][c,m,j]=layer1_alarm;REC['d'][c,m,j]=min(max(delta_j,0.),s.delta_cap);REC['lev'][c,m,j]=layer1_level
        REC['agg'][c,m,j]=s._agg_excess*s._agg_share.get(j,0.);REC['agg2'][c,m,j]=s.sub._agg_excess*s.sub._agg_share.get(j,0.)
        REC['tp'][c,m,j]=layer3_flag;REC['wf'][c,m,j]=layer3_witness_flag;REC['wr'][c,m,j]=layer3_witness_residual_flag
        super().accumulate(j,layer1_alarm,delta_j,layer3_flag,layer1_level,swarm_avg_level,layer3_witness_flag,layer3_witness_residual_flag)
S.EvidenceTracker=R2
def key(ov,s): return hashlib.md5(json.dumps([sorted(ov.items()),s]).encode()).hexdigest()[:12]
def path(ov,s): return f'{OUT}/{key(ov,s)}.npz'
def go(a):
    ov,s=a;p=path(ov,s)
    if os.path.exists(p): return
    n=ov.get('N',15);z=lambda t:np.zeros((250,n,n),t)
    REC.clear();REC.update(cnt=0,true=[],rep=[],l1=z(bool),d=z('f4'),lev=z('f4'),agg=z('f4'),agg2=z('f4'),tp=z(bool),wf=z(bool),wr=z(bool))
    m=E.run_one(s,cycles=250,**ov)
    np.savez_compressed(p+'.tmp.npz',meta=json.dumps(dict(ov=ov,seed=s,m={k:(None if v is None else float(v)) for k,v in m.items() if isinstance(v,(int,float,np.number,bool,type(None)))})),
      **{k:REC[k] for k in('l1','d','lev','agg','agg2','tp','wf','wr')},true=np.array(REC['true'],'f4'),rep=np.array(REC['rep'],'f4'),victims=np.array(S.VICTIMS),attacker=S.ATTACKER);os.replace(p+'.tmp.npz',p)
def jobs():
    J=[]
    r=lambda n,**o:[J.append((o,s)) for s in range(1,n+1)]
    r(20);r(20,ATTACK_PROFILE='none')
    for h in(6.,9.,18.,25.): r(20,HEARING_RANGE_M=h)
    r(20,ATTACK_PROFILE='ramp');r(20,ATTACK_PROFILE='ramp',ATTACK_SOPHISTICATION='smart')
    for b in(.25,.5): r(20,N_VICTIMS=14,ATTACK_MAGNITUDE_M=b,ATTACK_STEP_SIZE_M=b,ATTACK_SOPHISTICATION='smart')
    for v in(1,2,5,8): r(20,N_VICTIMS=v)
    for n in(4,6,8,10,12,14,16,18,20): r(10,N=n)
    for p in('constant','oscillating','intermittent'): r(10,ATTACK_PROFILE=p)
    r(10,ATTACK_PROFILE='fictitious_point',ATTACK_SOPHISTICATION='smart',USE_WITNESS_RESIDUAL_GATE=True)
    return J
if __name__=='__main__':
    from multiprocessing import Pool
    os.makedirs(OUT,exist_ok=True);J=jobs();t=time.time();print(len(J),flush=True)
    with Pool(2) as p:
        for i,_ in enumerate(p.imap(go,J)):
            if i%10==0: print(i,round(time.time()-t),flush=True)
    print('DONE',round(time.time()-t))
