import fast,time,numpy as np,csv
S,E=fast.S,fast.E
rng=np.random.default_rng(1);mx=0
for n in (4,5,8,15):
    for _ in range(5):
        P=rng.normal(0,8,(n,2));D=np.linalg.norm(P[:,None]-P[None],axis=2);e=np.triu(rng.normal(0,.05,(n,n)),1);D=abs(D+e+e.T);D[0,1]=D[1,0]=D[0,1]+2
        q=np.triu(rng.uniform(.5,1,(n,n)),1);q=q+q.T
        mx=max(mx,abs(fast._orig(D,loss_fn="tukey",prior_weights=q)-fast.fast_loo(D,loss_fn="tukey",prior_weights=q)).max())
print("max Layer2 diff",mx)
rows=list(csv.DictReader(open(fast.os.path.join(fast.ROOT,'results_sim','stageA','connectivity','raw_results.csv'))))
for hr,s in ((12.,1),(25.,2),(18.,3)):
    t=time.time();m,_=fast.record(s,HEARING_RANGE_M=hr);r=[x for x in rows if float(x['HEARING_RANGE_M'])==hr and int(x['seed'])==s][0]
    print(hr,s,round(time.time()-t,1),'s',[(k,m[k],r[k]) for k in ('n_detected','n_false_positives','mean_latency_cycles')],flush=True)
