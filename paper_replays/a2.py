from an import *
D=[load({},s) for s in range(1,21)];N=[load({'ATTACK_PROFILE':'none'},s) for s in range(1,21)]
def nofa(R,**k):
    # all declarations by the 14 honest observers in no-attack runs (the nominal attacker included as subject)
    out=[]
    for r in R:
        d=decl(E(r,**{a:b for a,b in k.items() if a in('off','rolem','rng','wit')}),**{a:b for a,b in k.items() if a in('th','decay')});ob=[i for i in range(15) if i!=1];out.append(int((d[ob]>=0).sum()))
    return out
def go(nm,**k):
    ek={a:b for a,b in k.items() if a in('off','rolem','rng','wit')};dk={a:b for a,b in k.items() if a in('th','decay')}
    print('%-34s'%nm,row([met(decl(E(r,**ek),**dk),r) for r in D])[:150],'| noattack %.2f[%.2f,%.2f]'%boot(nofa(N,**k)),flush=True)
print('== ablation (range+resp roles)')
B=dict(rng=True,rolem='resp')
go('published');go('full',**B)
go('- Layer 1 alarm',off=('l1',),**B);go('- all Layer 1 terms',off=('l1','k','agg'),**B)
go('- Layer 2 (d,cooc)',off=('d','k'),**B);go('- cooc',off=('k',),**B);go('- agg',off=('agg',),**B)
go('- two-party',off=('tp',),**B);go('- witness',off=('wf',),**B);go('- all Layer 3',off=('tp','wf'),**B)
go('only Layer 1 alarm',off=('d','k','agg','tp','wf'),**B);go('only Layer 2',off=('l1','k','agg','tp','wf'),**B);go('only Layer 3',off=('l1','d','k','agg'),**B)
print('== theta')
for th in(1.5,2,3,4,5,5.9,8,12,16,24): go('th %.1f'%th,th=th,**B)
print('== half-life (cycles)')
for hl in(5,10,20,50,100,200): go('hl %d'%hl,decay=.5**(1/hl),**B)
print('== baselines, theta sweeps')
for th in(.2,.39,.5,1,2,3,5,8,12,20): go('L1 only th %.1f'%th,off=('d','k','agg','tp','wf'),th=th,**B)
for th in(.5,1,1.5,2,2.5,3,3.5,4): go('L2 only th %.1f'%th,off=('l1','k','agg','tp','wf'),th=th,**B)
