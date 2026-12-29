import ana as X,flights as A,numpy as np,json,collections,functools
@functools.lru_cache(None)
def one(k,s,gate,wit):
    m,r=X.load(json.loads(k),s);wr=r['wr'] if gate else 0*r['wr'];wf=r['wf'] if wit else 0*r['wf'];wr=wr.astype(bool);wf=wf.astype(bool)
    return {str(u):X.metrics(X.declare(r['soft'],r['tp'],wf,wr,u),int(r['attacker']),r['victims']) for u in ('old',('new',2),('new',5),('new',10),('new',20),('new',None))}
bad=0;tot=0;G=collections.OrderedDict()
for sw,row,ov,s in A.paper():
    gate=row.get('USE_WITNESS_RESIDUAL_GATE')=='True';wit=row.get('LAYER3_USE_WITNESS','True')!='False'
    o=one(json.dumps(ov,sort_keys=True),s,gate,wit);x=o['old'];tot+=1
    l=float(row['mean_latency_cycles']) if row['mean_latency_cycles'] else np.nan
    ok=abs(x['cov']-float(row['coverage']))<1e-9 and x['fp']==int(row['n_false_positives']) and (abs(x['lat']-l)<1e-6 or (np.isnan(x['lat']) and np.isnan(l)))
    if not ok:
        bad+=1
        if bad<8: print('MISMATCH',sw,ov,s,x,row['coverage'],row['n_false_positives'],l)
    G.setdefault((sw,tuple((c,row[c]) for c in A.SW[sw]+[c for c in('USE_WITNESS_RESIDUAL_GATE','LAYER3_USE_WITNESS') if c in row])),[]).append(o)
print('rows',tot,'mismatch vs published',bad)
for k,v in G.items():
    c={'attack_profile':'bcov','smart_attacker_witness':'vcov'}.get(k[0],'cov');l={'attack_profile':'blat','smart_attacker_witness':'vlat'}.get(k[0],'lat')
    print(k[0],[b for _,b in k[1]],' | '.join(f"{u}: {X.ci([o[u][c] for o in v])[0]:.3f}±{X.ci([o[u][c] for o in v])[1]:.3f} lat {X.ci([o[u][l] for o in v])[0]:.1f} FP {np.mean([o[u]['fp'] for o in v]):.2f} vlat {X.ci([o[u]['vlat'] for o in v])[0]:.1f}" for u in ('old',"('new', 10)")))
print('\nW sensitivity (max change vs new10 across all configs): cov, fp')
for u in ("('new', 2)","('new', 5)","('new', 20)","('new', None)"):
    print(u,max(abs(np.nanmean([o[u]['cov']-o["('new', 10)"]['cov'] for o in v])) for v in G.values()),max(abs(np.mean([o[u]['fp']-o["('new', 10)"]['fp'] for o in v])) for v in G.values()))
