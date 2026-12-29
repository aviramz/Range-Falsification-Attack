import ana as X,flights as A,numpy as np,collections
G=collections.OrderedDict()
for sw,row,ov,s in A.paper():
    if sw not in('n_connectivity_interaction','n_drones','n_victims','connectivity'): continue
    m,r=X.load(ov,s);a=int(r['attacker']);n=r['true'].shape[1];d=X.declare(r['soft'],r['tp'],r['wf'],0*r['wr']>0,'old')
    q=X.metrics(d,a,r['victims']);H=ov.get('HEARING_RANGE_M',12.)
    # attacker audible to each bystander: share of cycles
    V=set(r['victims'].tolist());by=[i for i in range(n) if i!=a and i not in V]
    au=[(r['true'][60:,i,a]<H).mean() for i in by];q['aud']=float(np.mean(au)) if by else np.nan
    q['det_given_aud']=[(d[i,a]>=0,x) for i,x in zip(by,au)]
    G.setdefault((sw,tuple(row[c] for c in A.SW[sw])),[]).append(q)
for k,v in G.items():
    e=[t for o in v for t in o['det_given_aud']];hi=[x for x,u in e if u>.5];lo=[x for x,u in e if u<=.5]
    print(k[0][:12],*k[1],'cov %.3f'%X.ci([o['cov'] for o in v])[0],'vcov %.3f'%X.ci([o['vcov'] for o in v])[0],'BYST %.3f ± %.3f'%X.ci([o['bcov'] for o in v]),'aud %.2f'%np.nanmean([o['aud'] for o in v]) if e else '','det|aud>.5 %.2f (n=%d) det|not %.2f'%(np.mean(hi) if hi else np.nan,len(hi),np.mean(lo) if lo else np.nan))
