import ana as X,flights as A,numpy as np
from multiprocessing import Pool
RULES=['old',('new',10)]
NONE=dict(ATTACK_PROFILE='none')
def glitch(s):
    m,r=X.load(NONE,s);rng=np.random.default_rng(900+s);z=np.zeros_like(r['tp']);out={}
    C,n=z.shape[:2];a=int(r['attacker'])
    ob=np.array([(i,j) for i in range(n) for j in range(n) if i!=j and a not in(i,j)])
    inc=r['soft'].max();out['maxsoft']=inc
    base={}
    for u in [('old')]+[('new',w) for w in(2,5,10,20,None)]:
        base[u]=X.declare(r['soft'],r['tp'],r['wf'],z,u)
    # one two-party glitch on each honest ordered pair, once per run
    t=r['tp'].copy();c=rng.integers(60,240,len(ob));t[c,ob[:,0],ob[:,1]]=True
    for u in base:
        d=X.declare(r['soft'],t,r['wf'],z,u);out['one',u]=(d[ob[:,0],ob[:,1]]>=0).mean();out['base',u]=(base[u][ob[:,0],ob[:,1]]>=0).mean()
    for p in(1e-4,1e-3,1e-2):
        t=r['tp']|((rng.random(z.shape)<p));
        for u in base: out[p,u]=(X.declare(r['soft'],t,r['wf'],z,u)[ob[:,0],ob[:,1]]>=0).mean()
    return out
def dep(a):
    ov,s,tag=a;m,r=X.load(ov,s);out={}
    for M,agg in((1,'mean'),(5,'mean')):
        for mod in('indep','dep'):
            wf,wr=X.witness(r,np.random.default_rng([s,M,7]),M,agg,mod)
            for g in(0,1):
                for u in RULES: out[M,agg,mod,g,u]=X.metrics(X.declare(r['soft'],r['tp'],wf,wr&bool(g),u),int(r['attacker']),r['victims'])
    for u in RULES: out['nowit',u]=X.metrics(X.declare(r['soft'],r['tp'],0*wf>0,0*wf>0,u),int(r['attacker']),r['victims'])
    return tag,out
def lie(s):
    m,r=X.load(NONE,s);out={}
    for M,agg in((1,'mean'),):
        for L in(0.,4.,20.):
            wf,wr=X.witness(r,np.random.default_rng([s,M,int(L)]),M,agg,'dep',lie=L)
            for g in(0,1):
                for u in RULES: 
                    x=X.metrics(X.declare(r['soft'],r['tp'],wf,wr&bool(g),u),int(r['attacker']),r['victims']);out[M,agg,L,g,u]=(x['mutual']/91,x['fprate'])
    return out
if __name__=='__main__':
    with Pool(2) as p:
        R=p.map(glitch,range(1,21));print('max soft increment in one cycle, no attack',max(o['maxsoft'] for o in R))
        for k in R[0]:
            if k!='maxsoft': print('glitch',k,'%.4f ± %.4f'%X.ci([o[k] for o in R]))
        J=[(dict(ATTACK_PROFILE='fictitious_point',ATTACK_SOPHISTICATION='smart',USE_WITNESS_RESIDUAL_GATE=True,HEARING_RANGE_M=h),s,('fict',h)) for h in(6.,9.,12.,18.,25.) for s in range(1,11)]
        J+=[(dict(ATTACK_PROFILE='ramp',ATTACK_SOPHISTICATION='smart',N_VICTIMS=v,USE_WITNESS_RESIDUAL_GATE=True),s,('ramp',v)) for v in(1,3,7,10,14) for s in range(1,21)]
        D={}
        for t,o in p.imap(dep,J): D.setdefault(t,[]).append(o)
        for t,v in D.items():
            for k in v[0]:
                c='cov' if t[0]=='fict' else 'vcov'
                print(t,k,c,'%.3f ± %.3f'%X.ci([o[k][c] for o in v]),'vlat %.0f'%X.ci([o[k]['vlat'] for o in v])[0],'fp %.2f'%np.mean([o[k]['fp'] for o in v]))
        R=p.map(lie,range(1,21))
        for k in R[0]: print('lie',k,'mutual pairs %.3f ± %.3f'%X.ci([o[k][0] for o in R]),'fprate %.3f'%np.mean([o[k][1] for o in R]))
