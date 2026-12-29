import ana as X,flights as A,csv,numpy as np
H={}
for r in csv.DictReader(open(A.ST+'n_connectivity_interaction/raw_results.csv')): H.setdefault(int(r['N']),set()).add(float(r['HEARING_RANGE_M']))
def cell(n,v,h):
    o=[]
    for s in range(1,21):
        m,r=X.load(dict(N=n,N_VICTIMS=v,HEARING_RANGE_M=h),s);o.append((X.metrics(X.declare(r['soft'],r['tp'],r['wf'],0*r['wr']>0,'old'),int(r['attacker']),r['victims'])))
    return o
C={}
for n,v in((10,3),(20,3),(20,6)):
    for h,l in zip(sorted(H[n]),('sparse','medium','dense')):
        o=C[n,v,l]=cell(n,v,h);tp=sum(q['cov']*(n-1) for q in o);fp=sum(q['fp'] for q in o)
        print(n,v,l,h,*['%s %.3f±%.3f'%(k,*X.ci([q[k] for q in o])) for k in('cov','vcov','bcov','fprate')],'fp %.1f prec %.0f%%'%(fp/20,100*tp/(tp+fp)))
def diff(a,b,k):
    x=[q[k] for q in C[a]];y=[q[k] for q in C[b]];d=np.mean(y)-np.mean(x);se=(np.var(x,ddof=1)/20+np.var(y,ddof=1)/20)**.5;print(a,b,k,'%.3f ± %.3f'%(d,1.96*se))
for l in('sparse','medium'):
    for k in('cov','bcov'): diff((10,3,l),(20,3,l),k);diff((10,3,l),(20,6,l),k)
out=A.os.path.join(A.fast.ROOT,'review_analysis','results','swarm_size_victims.csv')
with open(out,'w',newline='') as fh:
    w=csv.writer(fh);w.writerow(['N','N_VICTIMS','level','seed','coverage','victim_coverage','bystander_coverage','n_false_positives'])
    for (n,v,l),o in C.items():
        for s,q in enumerate(o,1): w.writerow([n,v,l,s,q['cov'],q['vcov'],q['bcov'],q['fp']])
