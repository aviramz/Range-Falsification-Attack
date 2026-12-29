import sys,os,json,glob
from multiprocessing import Pool
import replay_variants as T
P={6:{'ekf_q':0.3,'cusum_h':20.0,'cusum_leak':0.98,'mag_h':20.0,'decay':0.99302,'theta':3.0},12:{'ekf_q':0.3,'cusum_h':10.0,'cusum_leak':0.95,'mag_h':20.0,'decay':0.98112,'theta':3.0}}
V={'naive':{},'smartDb_eq1':dict(smart=True),'smartDb_eq2':dict(smart=True,eq2=True),'both_eq1':dict(smart=True,both=True),'both_eq2':dict(smart=True,both=True,eq2=True)}
def go(a):
    run,v,l1=a;f='j_%s_%s_%d.json'%(run,v,l1)
    if os.path.exists(f): return json.load(open(f))
    n=12 if run.startswith('n12') else 6
    r=T.replay(run,l3_corr='initiator',delta=.02,wit_tol=1.,params=P[n],l1=l1,**V[v]);r.pop('smart',None)
    d=dict(run=run,v=v,l1=l1,n=n,det=r['detect_latency_s'],fp=r['fp_time'],cov=r['coverage'],stats={k:x for k,x in r['stats_mean_p99_n'].items() if 'err' in k});json.dump(d,open(f,'w'));return json.load(open(f))
if __name__=='__main__':
    runs=sorted(d for d in glob.glob('n*_seed*') if d.startswith(sys.argv[1]))
    J=[(r,v,l) for r in runs for v in (V if sys.argv[1]=='n6' else ('naive','both_eq1','both_eq2')) for l in(True,False)]
    with Pool(2) as p: json.dump(p.map(go,J,chunksize=1),open(f'out_{sys.argv[1]}.json','w'))
