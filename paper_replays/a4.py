from an import *
from a3 import first
import csv
B=dict(rng=True,rolem='resp')
def tieset(d,r):
    n=len(d);a=int(r['attacker']);V=set(r['victims'].tolist());ob=[i for i in range(n) if i!=a];o=[0,0]
    for i in ob:
        if d[i,a]<0: continue
        x=d[i,a];t=[j for j in ob if d[i,j]==x];m=[j for j in ob if 0<=d[i,j]<x]
        if t and not m: o[0]+=1;o[1]+=(len(t)==1 and t[0] in V)
    return o
print('== fresh seeds 21-40')
for nm,ov in(('default',{}),('ramp',{'ATTACK_PROFILE':'ramp'}),('none',{'ATTACK_PROFILE':'none'})):
  for v,off in(('full',()),('noL1',('l1','k','agg'))):
    for rg in((1,21),(21,41)):
        R=[load(ov,s) for s in range(*rg)];D=[decl(E(r,off=off,**B)) for r in R]
        fs=[first(d,r) for d,r in zip(D,R)];T={k:sum(f[k] for f in fs) for k in fs[0]}
        c=bootratio([f['att'] for f in fs],[f['att']+f['hon'] for f in fs]) if T['att']+T['hon'] else None
        ts=np.sum([tieset(d,r) for d,r in zip(D,R)],0)
        noatt=np.mean([(d[[i for i in range(15) if i!=1]]>=0).sum() for d in D])
        print(nm,v,rg,T,'correct',c and tuple(round(x,3) for x in c),'ties',ts,'mean cov %.3f'%np.mean([met(d,r)['cov'] for d,r in zip(D,R)]),'decl/run %.2f'%noatt)
print('== small smart ceiling 0.5')
for v,off in(('full',()),('noL1',('l1','k','agg'))):
    R=[load({'ATTACK_MAGNITUDE_M':.5,'ATTACK_STEP_SIZE_M':.5,'ATTACK_SOPHISTICATION':'smart'},s) for s in range(1,21)]
    print(v,row([met(decl(E(r,off=off,**B)),r) for r in R]))
print('== fict by range (mask on the 12 m flights), gate off/on')
for h in(6.,9.,12.,18.,25.):
    for g in(False,True):
        ms=[]
        for s in range(1,11):
            r=load({'ATTACK_PROFILE':'fictitious_point','ATTACK_SOPHISTICATION':'smart','USE_WITNESS_RESIDUAL_GATE':True},s);r['H']=h
            if not g: r['wr']=r['wr']&False
            ms.append(met(decl(E(r,**B)),r))
        print(h,g,row(ms))
print('== init-role attacker, ramp / smart ramp under range')
R=[load({'ATTACK_PROFILE':'ramp'},s) for s in range(1,21)]
for m in('resp','init'): print(m,row([met(decl(E(r,rng=True,rolem=m)),r) for r in R]))
print('== robust vs plain paired')
rows=list(csv.DictReader(open(__import__('os').environ['RFS_SIM']+'/results_sim/stageA/robust_vs_plain/raw_results.csv')))
g={(r['LAYER2_MODE'],int(r['seed'])):(float(r['coverage']),float(r['n_false_positives'])) for r in rows}
dd=[(g['robust',s][0]-g['plain',s][0]) for s in range(1,21)];df=[(g['robust',s][1]-g['plain',s][1]) for s in range(1,21)]
print('dcov',boot(dd),'t-ci',np.mean(dd),1.96*np.std(dd,ddof=1)/20**.5,'dFP',boot(df),'neg/pos',sum(x<0 for x in dd),sum(x>0 for x in dd))
print('== step size paired 3.0 vs 0.3; run-level intervals from raw csv')
E2=open('ci.txt','w')
for sw,key in(('connectivity','HEARING_RANGE_M'),('n_victims','N_VICTIMS'),('n_drones','N'),('attack_magnitude','ATTACK_STEP_SIZE_M'),('attack_profile','ATTACK_PROFILE'),('smart_attacker_witness','ATTACK_SOPHISTICATION'),('fictitious_point','HEARING_RANGE_M'),('robust_vs_plain','LAYER2_MODE')):
    G={}
    for r in csv.DictReader(open(__import__('os').environ['RFS_SIM']+f'/results_sim/stageA/{sw}/raw_results.csv')):
        k=(r[key],)+tuple(r[c] for c in('LAYER3_USE_WITNESS','USE_WITNESS_RESIDUAL_GATE') if c in r and sw in('smart_attacker_witness','fictitious_point'))
        G.setdefault(k,[]).append(r)
    for k,v in G.items():
        f=lambda c:[float(x[c]) if x.get(c) not in(None,'','nan') else np.nan for x in v]
        no=int(v[0]['n_others']);tp=f('n_detected');fp=f('n_false_positives')
        P=bootratio(tp,np.add(tp,fp)) if sum(tp)+sum(fp) else (np.nan,)*3
        o=[sw,*k,len(v)]+['cov %.2f [%.2f,%.2f]'%boot(f('coverage')),'vic %.2f [%.2f,%.2f]'%boot(f('victim_coverage')),'byst %.2f [%.2f,%.2f]'%boot(f('bystander_coverage')),'lat %.1f [%.1f,%.1f]'%boot(f('mean_latency_cycles')),'FP %.1f [%.1f,%.1f]'%boot(fp),'rate %.1f [%.1f,%.1f]'%tuple(100*np.array(boot(fp))/(no*(no-1))),'prec %.0f [%.0f,%.0f]'%tuple(100*np.array(P))]
        print(*o,file=E2)
E2.close();print(open('ci.txt').read())
