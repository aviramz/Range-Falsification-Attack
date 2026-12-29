import ana as X,flights as A,numpy as np,json,collections
# timing of honest-first accusations, per config
def show(sw,sel):
    T=collections.Counter()
    for w,row,ov,s in A.paper():
        if w!=sw or not sel(row): continue
        m,r=X.load(ov,s);d=X.declare(r['soft'],r['tp'],r['wf'],0*r['wr']>0,'old');a=int(r['attacker']);n=len(d);ob=[i for i in range(n) if i!=a];V=set(r['victims'].tolist())
        for i in ob:
            h=[d[i,j] for j in ob if j!=i and d[i,j]>=0];da=d[i,a] if d[i,a]>=0 else 10**9
            g='V' if i in V else 'B';T[g]+=1
            if h and min(h)<da: T[g+('hpre' if min(h)<60 else 'hpost')]+=1; T[g+('later' if da<10**9 else 'never')]+=1
            elif da<10**9 and h and min(h)==da:T[g+'tie']+=1
            elif da<10**9:T[g+'att']+=1; T[g+'att_and_honest_later']+=bool(h)
            else:T[g+'none']+=1
    print(sw,dict(T))

R=A.os.path.join(A.fast.ROOT,'results_sim','detector_calibration','')
for f in('n6_cv_train34','n6_cv_train45','n12_fix_tfrom10','n12_fix_tfrom15'):
    D=json.load(open(R+f+'.json'));n=D['n'];g=collections.OrderedDict()
    for r in D['evaluation'].get('recalibrated',[]):
        if '_none_' in r['run']: continue
        L=[v for v in r['latency_s'].values() if v is not None and v>=0];F=r.get('fp_times',[]);ff=min(F) if F else 1e9
        k=r['run'].rsplit('_seed',1)[0]+(' smart' if r['smart'] else '');q=g.setdefault(k,collections.Counter())
        q['runs']+=1;q['tp']+=len(L);q['fp']+=r['n_fp'];q['obs']+=n-1
        # rounding: latency 3 decimals, fp 2 decimals -> strict with margin
        q['sure']+=sum(v<ff-.006 for v in L);q['after']+=sum(v>=ff-.006 for v in L);q['never']+=n-1-len(L)
        # lower bound on observers whose first accusation is honest: FPs so far beyond what already-correct observers can absorb
        lo=0
        for t in sorted(set(F)):
            c=sum(x<=t for x in F);cor=sum(v<=t+.006 for v in L);lo=max(lo,int(np.ceil(max(0,c-(n-2)*cor)/(n-2))))
        q['lo_h']+=lo
    print(f,D['chosen'] and D['chosen']['cusum_h'])
    t=collections.Counter()
    for k,q in g.items(): t.update(q);print('  ',k,dict(q),'prec %.0f%%'%(100*q['tp']/(q['tp']+q['fp'])))
    print('   TOTAL',dict(t),'prec %.0f%%'%(100*t['tp']/max(1,t['tp']+t['fp'])))
