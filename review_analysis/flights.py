"""Every (configuration, seed) flight of the paper sweeps plus the added scenarios. Run: python review_analysis/flights.py [WORKERS]
Recordings (about 450 MB) go to $RFS_REC, default review_analysis/rec (git-ignored)."""
import fast,sys,csv,json,os,time,hashlib,numpy as np
from multiprocessing import Pool
ST=os.path.join(fast.ROOT,'results_sim','stageA','')
REC=os.environ.get('RFS_REC') or os.path.join(fast.ROOT,'review_analysis','rec')
SW=dict(connectivity=['HEARING_RANGE_M'],n_victims=['N_VICTIMS'],attack_magnitude=['ATTACK_STEP_SIZE_M'],attack_profile=['ATTACK_PROFILE'],n_drones=['N'],n_connectivity_interaction=['N','HEARING_RANGE_M'],fictitious_point=['HEARING_RANGE_M'],robust_vs_plain=['LAYER2_MODE'],smart_attacker_witness=['ATTACK_SOPHISTICATION'])
BASE=dict(fictitious_point=dict(ATTACK_PROFILE='fictitious_point',ATTACK_SOPHISTICATION='smart',USE_WITNESS_RESIDUAL_GATE=True),smart_attacker_witness=dict(ATTACK_PROFILE='ramp'))
DEF=dict(HEARING_RANGE_M=12.,N_VICTIMS=3,ATTACK_STEP_SIZE_M=1.2,ATTACK_PROFILE='staircase',N=15,LAYER2_MODE='robust',ATTACK_SOPHISTICATION='naive',USE_WITNESS_RESIDUAL_GATE=False)
def conv(k,v): return v if k in('ATTACK_PROFILE','LAYER2_MODE','ATTACK_SOPHISTICATION') else int(float(v)) if k in('N','N_VICTIMS') else float(v)
def norm(ov): return {k:v for k,v in ov.items() if DEF[k]!=v}
def key(ov,s): return hashlib.md5(json.dumps([sorted(norm(ov).items()),s]).encode()).hexdigest()[:12]
def path(ov,s): return os.path.join(REC,key(ov,s)+'.npz')
def paper():
    for sw,cols in SW.items():
        for r in csv.DictReader(open(ST+sw+'/raw_results.csv')):
            yield sw,r,{**BASE.get(sw,{}),**{c:conv(c,r[c]) for c in cols}},int(r['seed'])
def extra():
    for nv in (1,3,7,10,14):
        for s in range(1,21): yield dict(ATTACK_PROFILE='ramp',ATTACK_SOPHISTICATION='smart',N_VICTIMS=nv,USE_WITNESS_RESIDUAL_GATE=True),s
    for s in range(1,21): yield dict(ATTACK_PROFILE='none'),s
def go(a):
    ov,s=a;p=path(ov,s);os.makedirs(REC,exist_ok=True)
    if os.path.exists(p): return
    m,r=fast.record(s,**norm(ov)); np.savez_compressed(p+'.tmp.npz',meta=json.dumps(dict(ov=norm(ov),seed=s,m=m)),**r);os.replace(p+'.tmp.npz',p)
if __name__=='__main__':
    J={}
    for _,_,ov,s in paper(): J[key(ov,s)]=(ov,s)
    for ov,s in extra(): J[key(ov,s)]=(ov,s)
    J=[v for v in J.values()];J.sort(key=lambda a:-a[0].get('N',15)*a[0].get('HEARING_RANGE_M',12.))
    t=time.time();print(len(J),'jobs',flush=True)
    with Pool(int(sys.argv[1]) if len(sys.argv)>1 else 2) as p:
        for i,_ in enumerate(p.imap_unordered(go,J)):
            if i%20==0: print(i,round(time.time()-t),flush=True)
    print('DONE',round(time.time()-t),flush=True)
