import numpy as np
from scipy.stats import beta
rng=np.random.default_rng(1)
for T in(420,250):
    for sg,lab in((.5,'witness noise only'),(np.hypot(.5,.05),'plus 5 cm range noise')):
        tot=0;hit=0
        for _ in range(60 if T==420 else 30):
            n=200000;c=np.zeros(n);f=np.zeros(n,bool)
            for t in range(T):
                a=rng.random(n)<.7;r=np.abs(rng.normal(0,sg,n));c=np.where(a,np.maximum(0,c+r-.7),c);f|=c>4
            tot+=n;hit+=f.sum()
        lo=beta.ppf(.025,hit,tot-hit+1) if hit else 0;hi=beta.ppf(.975,hit+1,tot-hit)
        print(T,lab,hit,tot,'%.2e [%.1e,%.1e]'%(hit/tot,lo,hi),flush=True)
