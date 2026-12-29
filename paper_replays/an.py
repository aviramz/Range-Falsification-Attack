import numpy as np,json,rec2,sys
W=dict(l1=.4,d=.05,k=2.,agg=.5,tp=6.,wf=2.,wr=3.)
def load(ov,s):
    z=np.load(rec2.path(ov,s));return {k:z[k] for k in z.files if k!='meta'}|{'H':ov.get('HEARING_RANGE_M',12.),'ov':ov,'seed':s}
def role(r,mode):
    """two-party availability. 'both': simulator. 'proto': only the initiator (lower index); attacker initiates none ('resp') or all ('init') of its exchanges"""
    n=r['tp'].shape[1];a=int(r['attacker']);I,J=np.indices((n,n))
    if mode=='both': return np.ones((n,n),bool)
    m=I<J
    m[:,a]=(mode=='resp');m[a,:]=False
    return m
def E(r,off=(),rolem='both',rng=False,w=W,wit=True,resid=None):
    n=r['tp'].shape[1]
    L=lambda k:0. if k in off else w[k]
    e=L('l1')*r['l1']+L('d')*r['d']+L('k')*np.maximum(r['lev']-.4,0)*r['d']+L('agg')*(r['agg2'] if rng else r['agg'])
    e=e+L('tp')*(r['tp']&role(r,rolem))+L('wf')*r['wf']*(1 if wit else 0)
    if r['ov'].get('USE_WITNESS_RESIDUAL_GATE'): e=e+L('wr')*r['wr']
    if rng: e=e*(r['true']<r['H'])
    return e
def decl(e,th=3.,decay=1.,sus=2):
    if decay==1.: S=np.cumsum(e,0,dtype=float)
    else:
        S=np.zeros_like(e,dtype=float);x=np.zeros(e.shape[1:])
        for c in range(len(e)): x=x*decay+e[c];S[c]=x
    ok=S>th
    if sus==2: ok=ok[1:]&ok[:-1]
    d=np.where(ok.any(0),ok.argmax(0)+(sus-1),-1);np.fill_diagonal(d,-1);return d
def met(d,r):
    n=len(d);a=int(r['attacker']);V=set(r['victims'].tolist());ob=[i for i in range(n) if i!=a];by=[i for i in ob if i not in V]
    H=r['true'].mean(0)<r['H']
    da=d[ob,a];h=d[np.ix_(ob,ob)]
    BIG=10**9;first=dict(att=0,hon=0)
    for i in ob:
        x=d[i,a] if d[i,a]>=0 else BIG;y=min([d[i,j] for j in ob if d[i,j]>=0],default=BIG)
        if x<y: first['att']+=1
        elif y<x: first['hon']+=1
    f=lambda v:float(np.mean(v)) if len(v) else np.nan
    return dict(cov=f(da>=0),v=f(d[sorted(V),a]>=0),b=f(d[by,a]>=0),tp=int((da>=0).sum()),fp=int((h>=0).sum()),fpr=(h>=0).sum()/((n-1)*(n-2)),
      aud=f(H[ob,a]),covaud=f(d[[i for i in ob if H[i,a]],a]>=0),audn=int(H[ob,a].sum()),vaud=f(H[sorted(V),a]),vlat=[int(x)-60 for x in d[sorted(V),a] if x>=0],lat=[int(x)-60 for x in da if x>=0],**first,
      pairs=int((h>=0).sum()),honaud=int(H[np.ix_(ob,ob)].sum()-len(ob)*0-len(ob)) )
def boot(vals,B=4000,seed=0):
    v=np.asarray(vals,float);v=v[~np.isnan(v)];rg=np.random.default_rng(seed)
    if len(v)==0: return np.nan,np.nan,np.nan
    m=v[rg.integers(0,len(v),(B,len(v)))].mean(1);return v.mean(),*np.percentile(m,[2.5,97.5])
def bootratio(a,b,B=4000,seed=0):
    a=np.asarray(a,float);b=np.asarray(b,float);rg=np.random.default_rng(seed);ix=rg.integers(0,len(a),(B,len(a)))
    den=b[ix].sum(1);q=a[ix].sum(1)[den>0]/den[den>0]
    return a.sum()/b.sum(),*np.percentile(q,[2.5,97.5])
def row(ms):
    g=lambda k:[m[k] for m in ms]
    p=bootratio(g('tp'),[m['tp']+m['fp'] for m in ms]) if sum(m['tp']+m['fp'] for m in ms) else (np.nan,)*3
    f1=sum(g('att'))/max(1,sum(g('att'))+sum(g('hon')))
    F=lambda t:'%.2f[%.2f,%.2f]'%t
    return 'cov '+F(boot(g('cov')))+' v '+F(boot(g('v')))+' b '+F(boot(g('b')))+' FP %.1f[%.1f,%.1f]'%boot(g('fp'))+' prec '+F(p)+' first %.2f'%f1+' vlat %.0f lat %.0f'%(np.mean(sum(g('vlat'),[]) or [np.nan]),np.mean(sum(g('lat'),[]) or [np.nan]))+' aud %.2f vaud %.2f covaud %.2f'%(np.mean(g('aud')),np.mean(g('vaud')),np.nansum([m['covaud']*m['audn'] for m in ms])/max(1,sum(g('audn'))))
