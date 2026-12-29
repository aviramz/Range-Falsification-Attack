"""Paper figures: vector PDF, column width, no text embedded beyond axes and legends. python figs.py OUT_DIR"""
import sys;
import csv,collections,numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from an import *
ST=__import__('os').environ['RFS_SIM']+'/results_sim/stageA/';OUT=sys.argv[1]+'/'
B1,O,A,V='#257de0','#f47230','#00b894','#6a4ce2';INK,INK2,GR='#191919','#555555','#e7e7e7'
plt.rcParams.update({'font.size':8,'axes.titlesize':8,'legend.fontsize':7,'axes.edgecolor':'#c2c2c2','text.color':INK,'axes.labelcolor':INK,'xtick.color':INK2,'ytick.color':INK2,'axes.grid':True,'grid.color':GR,'grid.linewidth':.5,'axes.axisbelow':True,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'lines.linewidth':1.5,'lines.markersize':4,'pdf.fonttype':42})
def rd(s): return list(csv.DictReader(open(ST+s+'/raw_results.csv')))
def fl(x): return float(x) if x not in('','nan',None) else np.nan
def grp(rows,key,f):
    g=collections.OrderedDict()
    for r in rows:
        k=tuple(r[c] for c in key);g.setdefault(k,[]).append(f(r))
    return {k:boot(v) for k,v in g.items()}
def eb(ax,x,b,**k):
    m=np.array(list(b));ax.errorbar(x,m[:,0],[m[:,0]-m[:,1],m[:,2]-m[:,0]],capsize=2,elinewidth=.8,**k)
rate=lambda r:100*float(r['n_false_positives'])/(int(r['n_others'])*(int(r['n_others'])-1))
W=3.4
def save(f,n): f.tight_layout(pad=.4,w_pad=1.2);f.savefig(OUT+n+'.pdf');plt.close(f)
# connectivity
r=rd('connectivity');c=grp(r,['HEARING_RANGE_M'],lambda r:100*fl(r['coverage']));p=grp(r,['HEARING_RANGE_M'],rate);x=[float(k[0]) for k in c]
en={6.:load,9.:0,12.:0,18.:0,25.:0};ec=[]
for h in x:
    ms=[met(decl(E(q,rng=True,rolem='resp')),q) for q in (load({} if h==12. else {'HEARING_RANGE_M':h},s) for s in range(1,21))];ec.append(tuple(100*v for v in boot([m['cov'] for m in ms])))
f,a=plt.subplots(1,2,figsize=(W,1.9));eb(a[0],x,c.values(),marker='o',color=B1,label='all pairs range');eb(a[0],x,ec,marker='s',color=O,ls='--',label='range enforced');a[0].set_ylim(0,105);a[0].set_ylabel('Coverage (%)');a[0].legend(loc='lower right')
eb(a[1],x,p.values(),marker='o',color=B1);a[1].set_ylim(0,32);a[1].set_ylabel('False-positive rate (%)')
for q in a:q.set_xlabel('Hearing range (m)');q.set_xticks([6,12,18,25])
save(f,'eval_connectivity')
# N tradeoff
r=rd('n_drones');c=grp(r,['N'],lambda r:100*fl(r['coverage']));p=grp(r,['N'],rate);l=grp(r,['N'],lambda r:fl(r['mean_latency_cycles']));N=[int(k[0]) for k in c]
f,a=plt.subplots(figsize=(W,1.9));eb(a,N,c.values(),marker='o',color=B1,label='Coverage');eb(a,N,p.values(),marker='s',ls='--',color=O,label='False-positive rate');a.set_ylim(0,105);a.set_xticks(N);a.set_xlabel('Swarm size $N$');a.set_ylabel('%');a.legend(loc='upper right',ncol=2);a.set_ylim(0,118);a.set_yticks([0,25,50,75,100]);save(f,'eval_n_tradeoff')
IL={4:.0295,6:.0505,8:.0755,10:.1045,12:.1375,14:.1745,16:.2155,18:.2605,20:.3095}
f,a=plt.subplots(1,2,figsize=(W,1.9));eb(a[0],N,l.values(),marker='o',color=B1);a[0].set_ylim(0,110);a[0].set_ylabel('Latency (cycles)')
L=[l[(str(n),)] for n in N];eb(a[1],N,[tuple(v*n*(n-1)/2*.01 for v in q) for n,q in zip(N,L)],marker='o',color=B1,label='sequential');eb(a[1],N,[tuple(v*IL[n] for v in q) for n,q in zip(N,L)],marker='s',ls='--',color=O,label='interleaved');a[1].set_ylabel('Latency (s)');a[1].set_ylim(0,200);a[1].legend(loc='upper left')
for q in a:q.set_xticks([4,8,12,16,20]);q.set_xlabel('Swarm size $N$')
save(f,'eval_detection_latency')
# robust vs plain
r=rd('robust_vs_plain');c=grp(r,['LAYER2_MODE'],lambda r:100*fl(r['coverage']));p=grp(r,['LAYER2_MODE'],rate)
f,a=plt.subplots(1,2,figsize=(W,1.6))
for q,d,t in((a[0],p,'False-positive rate (%)'),(a[1],c,'Coverage (%)')):
    m=np.array([d[('plain',)],d[('robust',)]]);q.bar(['plain','robust'],m[:,0],yerr=[m[:,0]-m[:,1],m[:,2]-m[:,0]],width=.5,color=['#8a8a8a',B1],capsize=2,error_kw=dict(lw=.8));q.set_ylabel(t);q.grid(axis='x',visible=False)
    for i,v in enumerate(m): q.text(i,v[2]+(1 if q is a[0] else 2),'%.1f'%v[0] if q is a[0] else '%.0f'%v[0],ha='center',fontsize=7)
a[0].set_ylim(0,25);a[1].set_ylim(0,100);save(f,'eval_robust_vs_plain')
# heatmap: single-hue sequential
from matplotlib.colors import LinearSegmentedColormap as LS
cm=LS.from_list('b',['#e8f2fe','#84b9f3','#257de0','#0e3d7e']);g=collections.defaultdict(list)
for q in csv.DictReader(open(__import__('os').environ['RFS_SIM']+'/review_analysis/results/swarm_size_victims.csv')): g[(int(q['N']),int(q['N_VICTIMS']),q['level'])].append(q)
R=[(10,3),(20,3),(20,6)];Lv=['sparse','medium','dense'];f,a=plt.subplots(1,2,figsize=(W,1.6))
for k,(q,col,t) in enumerate(zip(a,('coverage','bystander_coverage'),('All drones','Bystanders only'))):
    M=[[np.mean([float(z[col]) for z in g[(n,v,l)]]) for l in Lv] for n,v in R];q.imshow(M,cmap=cm,vmin=0,vmax=1,aspect='auto');q.grid(False);q.set_xticks(range(3),Lv);q.set_yticks(range(3),['$N$=%d, %d v.'%z for z in R] if k==0 else ['']*3);q.set_title(t);q.tick_params(length=0)
    for i,w in enumerate(M):
        for j,v in enumerate(w): q.text(j,i,'%.2f'%v,ha='center',va='center',color='white' if v>.5 else INK)
save(f,'eval_interaction_heatmap')
# witness
r=rd('smart_attacker_witness');c=grp(r,['ATTACK_SOPHISTICATION','LAYER3_USE_WITNESS'],lambda r:100*fl(r['victim_coverage']));f,a=plt.subplots(figsize=(W,1.7))
for i,(w,col,lab) in enumerate((('False','#8a8a8a','witness off'),('True',B1,'witness on'))):
    m=np.array([c[(s,w)] for s in('naive','smart')]);xx=np.arange(2)+(i-.5)*.32;a.bar(xx,m[:,0],.3,yerr=[m[:,0]-m[:,1],m[:,2]-m[:,0]],color=col,label=lab,capsize=2,error_kw=dict(lw=.8))
    for u,v in zip(xx,m): a.text(u,v[2]+2,'%.0f'%v[0],ha='center',fontsize=7)
a.set_xticks([0,1],['naive attacker','smart attacker']);a.grid(axis='x',visible=False);a.set_ylim(0,135);a.set_yticks([0,50,100]);a.set_ylabel('Victim coverage (%)');a.legend(ncol=2,loc='upper center');save(f,'eval_witness')
# fictitious
r=rd('fictitious_point');c=grp(r,['HEARING_RANGE_M','USE_WITNESS_RESIDUAL_GATE'],lambda r:100*fl(r['coverage']));H=[6.,9.,12.,18.,25.]
f,a=plt.subplots(1,2,figsize=(W,2.0))
eb(a[0],H,[c[(str(h),'True')] for h in H],marker='o',color=B1,label='gate on');eb(a[0],H,[c[(str(h),'False')] for h in H],marker='^',color='#8a8a8a',label='gate off')
e=[]
for h in H:
    v=[]
    for s in range(1,11):
        q=load({'ATTACK_PROFILE':'fictitious_point','ATTACK_SOPHISTICATION':'smart','USE_WITNESS_RESIDUAL_GATE':True},s);q['H']=h;v.append(100*met(decl(E(q,rng=True,rolem='resp')),q)['cov'])
    e.append(boot(v))
eb(a[0],H,e,marker='s',ls='--',color=O,label='gate on, range enf.');a[0].set_ylim(0,128);a[0].set_yticks([0,25,50,75,100]);a[0].set_ylabel('Coverage (%)');a[0].set_ylim(0,105)
mx=[np.nanmax([fl(z['max_layer2_delta_attacker']) for z in r if float(z['HEARING_RANGE_M'])==h and z['USE_WITNESS_RESIDUAL_GATE']=='False'] or [np.nan]) if h>6 else np.nan for h in H]
a[1].plot(H,mx,marker='s',color=B1);a[1].axhline(.5,color=INK2,ls='--',lw=1);a[1].text(25,.47,r'cap $\Delta_{\max}$',ha='right',va='top',fontsize=7);a[1].set_ylim(0,.56);a[1].set_ylabel(r'Max. $\Delta$ of attacker (m$^2$)')
for q in a:q.set_xlabel('Hearing range (m)');q.set_xticks([6,12,18,25])
h_,l_=a[0].get_legend_handles_labels();f.tight_layout(pad=.4,w_pad=1.2,rect=(0,0,1,.9));f.legend(h_,l_,ncol=3,loc='upper center',fontsize=6.5);f.savefig(OUT+'eval_fictitious_point.pdf');plt.close(f)
# time course
t=np.arange(-60,190);f,a=plt.subplots(1,2,figsize=(W,2.0))
def tc(ov,rolem):
    vic=np.zeros(250);by=np.zeros(250);nv=nb=0;T=np.zeros(250);F=np.zeros(250)
    for s in range(1,21):
        q=load(ov,s);d=decl(E(q,rng=True,rolem=rolem));at=1;Hm=q['true'].mean(0)<12;vs=set(q['victims'].tolist())
        for i in range(15):
            if i==at: continue
            for j in range(15):
                if j!=i and d[i,j]>=0: (T if j==at else F)[d[i,j]:]+=1
            if not Hm[i,at]: continue
            z=np.zeros(250)
            if d[i,at]>=0:z[d[i,at]:]=1
            if i in vs: vic+=z;nv+=1
            else: by+=z;nb+=1
    return 100*vic/nv,100*by/nb,T,F,nv,nb
v,b,T,F,nv,nb=tc({},'resp');v2,b2,T2,F2,_,_=tc({'ATTACK_PROFILE':'ramp','ATTACK_SOPHISTICATION':'smart'},'init')
a[0].step(t,v,color=B1,where='post',label='victims, staircase');a[0].step(t,b,color=B1,ls='--',where='post',label='bystanders, staircase');a[0].step(t,v2,color=O,where='post',label='victims, smart ramp');a[0].step(t,b2,color=O,ls='--',where='post',label='bystanders, smart ramp');a[0].set_ylabel('Declared the attacker (%)');a[0].set_ylim(0,105)
with np.errstate(all='ignore'): P=100*T/(T+F);P2=100*T2/(T2+F2)
a[1].plot(t[60:],P[60:],color=B1,label='staircase');a[1].plot(t[60:],P2[60:],color=O,label='smart ramp');a[1].axhline(100/14,color=INK2,ls=':',lw=1,label='chance, $1/(N-1)$');a[1].set_ylim(0,100);a[1].set_ylabel('Precision so far (%)');a[1].text(188,9,'chance',ha='right',fontsize=6.5)
for q in a:q.set_xlabel('Cycles after onset');q.set_xlim(0,190);q.set_xticks([0,60,120,180])
h_,l_=a[0].get_legend_handles_labels();f.tight_layout(pad=.4,w_pad=1.2,rect=(0,0,1,.84));f.legend(h_,l_,ncol=2,loc='upper center',fontsize=6.5);f.savefig(OUT+'eval_time_course.pdf');plt.close(f)
for k in(5,11,20,50,100,150,189): i=k+60;print(k,'stair v %.0f b %.0f P %.0f (%d/%d)| ramp v %.0f b %.0f P %.0f (%d/%d)'%(v[i],b[i],P[i],T[i],T[i]+F[i],v2[i],b2[i],P2[i],T2[i],T2[i]+F2[i]))
print(nv,nb,mx,e)
