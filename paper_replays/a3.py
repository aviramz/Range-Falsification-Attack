from an import *
S=dict(default=({},20),none=({'ATTACK_PROFILE':'none'},20),constant=({'ATTACK_PROFILE':'constant'},10),ramp=({'ATTACK_PROFILE':'ramp'},20),ramp_smart=({'ATTACK_PROFILE':'ramp','ATTACK_SOPHISTICATION':'smart'},20),
 osc=({'ATTACK_PROFILE':'oscillating'},10),interm=({'ATTACK_PROFILE':'intermittent'},10),fict=({'ATTACK_PROFILE':'fictitious_point','ATTACK_SOPHISTICATION':'smart','USE_WITNESS_RESIDUAL_GATE':True},10),
 V1=({'N_VICTIMS':1},20),V2=({'N_VICTIMS':2},20),V5=({'N_VICTIMS':5},20),V8=({'N_VICTIMS':8},20),
 broad25=({'N_VICTIMS':14,'ATTACK_MAGNITUDE_M':.25,'ATTACK_STEP_SIZE_M':.25,'ATTACK_SOPHISTICATION':'smart'},20),broad50=({'N_VICTIMS':14,'ATTACK_MAGNITUDE_M':.5,'ATTACK_STEP_SIZE_M':.5,'ATTACK_SOPHISTICATION':'smart'},20),
 N6=({'N':6},10),N10=({'N':10},10),N20=({'N':20},10),h25=({'HEARING_RANGE_M':25.},20),h9=({'HEARING_RANGE_M':9.},20))
V=dict(full={},noL1=dict(off=('l1','k','agg')),noL2=dict(off=('d','k')),noTP=dict(off=('tp',)),noWit=dict(off=('wf','wr')) ,noL3=dict(off=('tp','wf','wr')),noagg=dict(off=('agg',)),nocooc=dict(off=('k',)))
def first(d,r):
    n=len(d);a=int(r['attacker']);ob=[i for i in range(n) if i!=a];o=dict(att=0,hon=0,tie=0,none=0)
    for i in ob:
        x=d[i,a] if d[i,a]>=0 else 10**9;y=min([d[i,j] for j in ob if d[i,j]>=0],default=10**9)
        o['none' if x==y==10**9 else 'tie' if x==y else 'att' if x<y else 'hon']+=1
    return o
if __name__=='__main__':
    for s,(ov,k) in S.items():
        R=[load(ov,i) for i in range(1,k+1)]
        for v,kw in V.items():
            kw=dict(kw)
            ms=[];fs=[]
            for r in R:
                e=E(r,rng=True,rolem='resp',**kw)
                d=decl(e);ms.append(met(d,r));fs.append(first(d,r))
            T={k2:sum(f[k2] for f in fs) for k2 in fs[0]};nn=sum(T.values())
            g=lambda q:np.nanmean([m[q] for m in ms])
            tp=sum(m['tp'] for m in ms);fp=sum(m['fp'] for m in ms)
            print('%-10s %-7s cov %.2f v %.2f b %.2f FP %.1f prec %.2f | first att %.2f hon %.2f tie %.2f none %.2f corr %.2f'%(s,v,g('cov'),g('v'),g('b'),g('fp'),tp/max(1,tp+fp),T['att']/nn,T['hon']/nn,T['tie']/nn,T['none']/nn,T['att']/max(1,T['att']+T['hon'])),flush=True)
