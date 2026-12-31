"""Figures 6 and 7. Usage: python fig_outcomes.py OUT_DIR"""
import json, sys
from common import *
OUT = sys.argv[1]
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.patches import Patch
INK='#1F2A3C';MU='#56647A';B='#1F6FB2';R_='#C8202F';AM='#F2A33A';G='#DDE3EA'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Nimbus Sans','Liberation Sans','DejaVu Sans'],'font.size':8,'axes.edgecolor':'#b8c0cc','text.color':INK,'axes.labelcolor':INK,'xtick.color':MU,'ytick.color':MU,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
X=json.load(open(os.path.join(RESULTS, 'outcomes.json')));f,a=plt.subplots(1,2,figsize=(3.45,2.35),sharey=True)
for q,k,t in((a[0],'det','Proposed rule'),(a[1],'full','Full score')):
    for i,h in enumerate((6,9,12,18,25)):
        T=X['hear%d'%h][k]['T'];n=sum(T.values());b=0
        for key,c in(('att',B),('tie',AM),('hon',R_),('none',G)):
            v=100*T[key]/n;q.bar(i,v,.72,bottom=b,color=c,edgecolor='white',lw=.8);b+=v
    q.set_xticks(range(5),[6,9,12,18,25]);q.set_xlabel('Hearing range (m)');q.set_title(t,loc='left',fontsize=8);q.tick_params(axis='x',length=0)
a[0].set_ylabel('Share of drones (%)');f.legend(handles=[Patch(color=c,label=l) for c,l in((B,'accuses attacker'),(R_,'accuses honest drone'),(AM,'undecided'),(G,'no accusation'))],ncol=2,loc='lower center',frameon=False,fontsize=7.2,handlelength=1,columnspacing=1.2)
f.tight_layout(pad=.3,w_pad=.8,rect=(0,.2,1,1));f.savefig(OUT+'/eval_outcomes.pdf');plt.close(f)
def tc(RR,off):
    c=np.zeros(250);h=np.zeros(250);N=0
    for r in RR:
        d=decl(evidence(r,'resp',off));a_=int(r['attacker']);n=len(d);H=r['true'].mean(0)<r['H']
        for i in range(n):
            if i==a_ or not H[i,a_]: continue
            N+=1;x=d[i,a_] if d[i,a_]>=0 else 10**9;y=min([d[i,j] for j in range(n) if j not in(i,a_) and d[i,j]>=0],default=10**9)
            if x<y:c[x:]+=1
            elif y<x:h[y:]+=1
    return 100*c/N,100*h/N
f,a=plt.subplots(1,2,figsize=(3.45,2.3),sharey=True);t=np.arange(-60,190)
for q,ov,ti in((a[0],{},'Staircase'),(a[1],RAMP,'Smart ramp')):
    RR=base(ov,20)
    for off,ls,nm in((NO_LAYER1,'-','rule'),(() ,(0,(4,2)),'full')):
        c,h=tc(RR,off);q.plot(t,c,color=B,lw=1.6,ls=ls);q.plot(t,h,color=R_,lw=1.6,ls=ls)
    q.axvline(0,color=MU,lw=.7);q.set_xlim(-60,190);q.set_ylim(0,100);q.set_xticks([-50,0,50,100,150]);q.set_title(ti,loc='left',fontsize=8);q.set_xlabel('Cycles after onset');q.grid(axis='y',color='#e7e7e7',lw=.5);q.set_axisbelow(True)
from matplotlib.lines import Line2D
a[0].set_ylabel('Drones in range (%)');f.legend(handles=[Line2D([],[],color=B,lw=1.6,label='accuse attacker, proposed rule'),Line2D([],[],color=B,lw=1.6,ls='--',label='full score'),Line2D([],[],color=R_,lw=1.6,label='accuse honest, proposed rule'),Line2D([],[],color=R_,lw=1.6,ls='--',label='full score')],ncol=2,loc='lower center',frameon=False,fontsize=7,columnspacing=1,handlelength=1.8)
f.tight_layout(pad=.3,w_pad=.8,rect=(0,.2,1,1));f.savefig(OUT+'/eval_time_course.pdf')
