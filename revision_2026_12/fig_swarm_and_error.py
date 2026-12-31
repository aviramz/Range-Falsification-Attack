"""Figures 1 and 8. Usage: python fig_swarm_and_error.py OUT_DIR"""
import os,sys;ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import json,numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
INK='#1F2A3C';MU='#56647A';B='#1F6FB2';R='#C8202F';TE='#12857A'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Nimbus Sans','Liberation Sans','DejaVu Sans'],'font.size':8.5,'axes.edgecolor':'#b8c0cc','text.color':INK,'axes.labelcolor':INK,'xtick.color':MU,'ytick.color':MU,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
D=ROOT+'/visualizations/data/';OUT=sys.argv[1]+'/'
z=np.load(D+'closed_loop_12_drones.npz');t=z['t'];p=z['pos'][...,:2]
f,a=plt.subplots(1,3,figsize=(7.0,3.0))
for q,T,ti in zip(a,(-1,7,13),('(a) 1 s before the attack','(b) 7 s after onset','(c) 13 s after onset')):
    k=abs(t-T).argmin();Y=p[1,k];X=p[0,k];c=X.mean(0) if T<13 else (Y.min(0)+Y.max(0))/2;Y=Y-c;X=X-c
    if T>0:
        q.scatter(*X.T,s=60,facecolor='none',edgecolor='#8a97a8',ls='--',lw=.8,zorder=1)
        for i in range(12):
            if i!=1:q.plot(*zip(Y[1],Y[i]),color=R,lw=.7,ls=(0,(3,2)),alpha=.75,zorder=1)
    h=[i for i in range(12) if i!=1];q.scatter(*Y[h].T,s=34,color=B,zorder=3,edgecolor='white',lw=.6);q.scatter(*Y[1],s=48,color=R,zorder=4,edgecolor='white',lw=.6)
    L=9.0 if T<13 else 26;q.set_xlim(-L,L);q.set_ylim(-L,L);q.set_aspect('equal');cc=Y.mean(0)
    for i in range(12):
        if T==13 and i!=1: continue
        v=Y[i]-cc;v=v/(np.linalg.norm(v)+1e-9)*(1.45 if T<13 else 2.9);q.text(*(Y[i]+v),'$D_{%d}$'%(i+1),ha='center',va='center',fontsize=8.5,color=R if i==1 else INK,weight='bold' if i==1 else None,zorder=5)
    q.set_title(ti,loc='left',fontsize=8.5);q.set_xlabel('x (m)')
a[0].set_ylabel('y (m)')
f.legend(handles=[Line2D([],[],marker='o',ls='',color=B,ms=5,label='honest drone'),Line2D([],[],marker='o',ls='',color=R,ms=6,label='attacker $D_2$'),Line2D([],[],color=R,lw=.9,ls='--',label='enlarged range'),Line2D([],[],marker='o',ls='',mfc='none',mec='#8a97a8',ms=6,label='same run without the attack')],ncol=4,loc='lower center',frameon=False,fontsize=8)
f.tight_layout(pad=.5,w_pad=.8,rect=(0,.09,1,1));f.savefig(OUT+'swarm_breaks.pdf',bbox_inches='tight',pad_inches=.03);plt.close(f)
# position error
z=np.load(D+'flight_12_drones.npz');at=1;k=abs(z['t']-(25+22)).argmin()
while not np.isfinite(z['est_err'][k]).all():k+=1
P=z['pos'][k][:,:2].astype(float);X=P+z['est_err'][k];c=P.mean(0);P=P-c;X=X-c;h=np.arange(12)!=at
f,a=plt.subplots(1,2,figsize=(6.6,2.9),gridspec_kw=dict(width_ratios=[1,1.45]));q=a[0]
for i in range(12):
    if i!=at:q.plot(*zip(P[i],X[at]),color='#7FA9CC',lw=.6,zorder=1)
q.scatter(*P[h].T,s=52,color=B,zorder=3,edgecolor='white',lw=.8);q.scatter(*X[h].T,s=130,facecolor='none',edgecolor=B,lw=.8,zorder=2)
q.annotate('',X[at],P[at],arrowprops=dict(arrowstyle='-|>',color=R,lw=1.6,shrinkA=4,shrinkB=6),zorder=5)
q.scatter(*P[at],s=60,color=R,zorder=4,edgecolor='white',lw=.8);q.scatter(*X[at],s=95,facecolor='white',edgecolor=R,ls='--',lw=1.3,zorder=4)
q.set_aspect('equal');q.set_xlabel('x (m)');q.set_ylabel('y (m)');L=abs(np.vstack([P,X])).max()+1.2;q.set_xlim(-L,L);q.set_ylim(-L,L);q.set_title('(a) 12 drones, 22 s after onset',loc='left',fontsize=8.5)
q.legend(handles=[Line2D([],[],marker='o',ls='',color=B,ms=5,label='honest drone'),Line2D([],[],marker='o',ls='',color=R,ms=5,label='attacker, true'),Line2D([],[],marker='o',ls='',mfc='white',mec=R,ms=6,label='attacker, from ranges')],frameon=False,fontsize=7.5,loc='upper center',bbox_to_anchor=(.45,-.2),ncol=3,handletextpad=.1,columnspacing=.8)
q=a[1];S=ROOT+'/results_sim/fictitious_replays/';N=json.load(open(S+'nav.json'));g=np.arange(-10,30.01,.25)
def med(k):
    V=[]
    for r,o,_,_ in N:
        t=np.array([x[0] for x in o]);v=np.array([x[1] if k else np.sqrt(np.mean(np.square(x[2:]))) for x in o]);V.append(np.interp(g,t,v,left=np.nan,right=np.nan))
    return np.array(V)
A=med(1);H=med(0)
q.axvspan(-10,0,color='#EEF4FA',lw=0)
for y in(.5,1.,1.4):q.axhline(y,color=MU,lw=.7,ls=(0,(4,3)))
q.text(-9.7,1.02,'alert limits compared',fontsize=7.5,color=MU)
q.fill_between(g,np.nanmin(A,0),np.nanmax(A,0),color=R,alpha=.18,lw=0);q.plot(g,np.nanmedian(A,0),color=R,lw=1.8);q.plot(g,np.nanmedian(H,0),color=B,lw=1.8)
q.text(21,1.56,'attacker',color=R,fontsize=8,weight='bold');q.text(17,.09,'honest drones',color=B,fontsize=8,weight='bold');q.text(-9.7,.2,'before\nattack',fontsize=7.5,color=MU)
sm=[min(v for v in r['det'].values() if v is not None) for n_ in('n6','n12') for r in json.load(open(S+f'out_{n_}.json')) if r['v']=='both_eq2' and not r['l1']]
for k,t_ in enumerate(sm):q.plot(t_,np.interp(t_,g,np.nanmedian(A,0)),marker='D',ms=5,color=TE,mec='white',mew=.6,ls='',label='first correct accusation in a run' if k==0 else None)
q.legend(frameon=False,fontsize=7.5,loc='upper left',bbox_to_anchor=(-.01,1.0),handletextpad=.3);q.set_xlabel('Time after onset (s)');q.set_ylabel('Relative position error (m)');q.set_ylim(0,1.95);q.set_xlim(-10,30);q.set_title('(b) All eight runs',loc='left',fontsize=8.5)
f.tight_layout(pad=.4,w_pad=1.5);f.savefig(OUT+'eval_position_error.pdf')
