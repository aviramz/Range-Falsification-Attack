import ana as X,flights as A,numpy as np,collections
G=collections.OrderedDict()
for sw,row,ov,s in A.paper():
    gate=row.get('USE_WITNESS_RESIDUAL_GATE')=='True';wit=row.get('LAYER3_USE_WITNESS','True')!='False'
    m,r=X.load(ov,s);d=X.declare(r['soft'],r['tp'],r['wf']&wit,r['wr']&gate,'old')
    a=int(r['attacker']);n=len(d);ob=[i for i in range(n) if i!=a];vic=set(r['victims'].tolist())
    BIG=10**9;q=dict(tp=0,fp=0,att=0,hon=0,tie=0,none=0,vatt=0,vn=0,batt=0,bhon=0,btie=0,bn=0,top=0,acc_h=[])
    assert (d[ob,a]>=0).sum()==int(row['n_detected'])
    for i in ob:
        da=d[i,a] if d[i,a]>=0 else BIG;h=[d[i,j] for j in ob if j!=i and d[i,j]>=0];dh=min(h) if h else BIG
        q['tp']+=da<BIG;q['fp']+=len(h)
        k='none' if da==dh==BIG else 'tie' if da==dh else 'att' if da<dh else 'hon';q[k]+=1
        if i in vic: q['vn']+=1;q['vatt']+=k=='att'
        else:
            q['bn']+=1
            if k in('att','hon','tie'): q['b'+k]+=1
    cnt=[(d[ob,j]>=0).sum() for j in range(n)]; q['top']=int(cnt[a]>max(cnt[j] for j in ob)); q['maxh']=max(cnt[j] for j in ob)
    fc=min([x for x in d[ob,a] if x>=0],default=BIG);fh=min([d[i,j] for i in ob for j in ob if d[i,j]>=0],default=BIG);q['swarmfirst']=int(fc<fh)
    G.setdefault((sw,tuple(row[c] for c in A.SW[sw]+[c for c in('USE_WITNESS_RESIDUAL_GATE','LAYER3_USE_WITNESS') if c in row])),[]).append(q)
print('sweep | precision pooled | mean TP FP | first: att/hon/tie/none % of observers | victims att-first % | bystanders att/hon/tie % | attacker most-accused runs | max accusers of an honest | swarm-first correct')
for k,v in G.items():
    S=lambda f:sum(o[f] for o in v);N=S('att')+S('hon')+S('tie')+S('none');t=S('tp')+S('fp')
    print(k[0],*k[1],'| P %.1f%%'%(100*S('tp')/t) if t else '| P n/a','| %.1f %.1f'%(S('tp')/len(v),S('fp')/len(v)),'| '+'/'.join('%.0f'%(100*S(f)/N) for f in('att','hon','tie','none')),'| v %.0f'%(100*S('vatt')/max(S('vn'),1)),'| b '+'/'.join('%.0f'%(100*S('b'+f)/max(S('bn'),1)) for f in('att','hon','tie')),'| top %d/%d'%(S('top'),len(v)),'| maxh %.1f'%(S('maxh')/len(v)),'| sf %d'%S('swarmfirst'))
