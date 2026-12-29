import json,numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt,position_error as nav,replay_variants as T
from matplotlib.lines import Line2D
INK='#1F2A3C';MU='#56647A';B='#1F6FB2';R='#C8202F';TE='#12857A'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Nimbus Sans','Helvetica','Arial','Liberation Sans','DejaVu Sans'],'font.size':8,'axes.edgecolor':'#b8c0cc','text.color':INK,'axes.labelcolor':INK,'xtick.color':MU,'ytick.color':MU,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
run='n12_fict_ramp_seed1';tx,rx,w,ac,_=T.load(run);n=12;at=ac['attacker'];on=ac['onset_s'];tr=T.load_traj(run,n);h=np.array([i!=at for i in range(n)])
for c in T.build_cycles(tx,rx,w,n):
    if c['t0']<on+22: continue
    D=np.full((n,n),np.nan);np.fill_diagonal(D,0)
    for f in c['reports'].values():
        s,r,_=T.parse_report(f['bytes'])
        for p,d in r.items(): D[s,p]=D[p,s]=d
    if not np.isnan(D).any(): break
P,_=tr(c['t0']);X=nav.align(nav.rng(D),P,h);cen=P.mean(0);P=P-cen;X=X-cen
f,a=plt.subplots(1,2,figsize=(6.3,2.9),gridspec_kw=dict(width_ratios=[1,1.45]))
q=a[0]
for i in range(n):
    if i!=at: q.plot(*zip(P[i],X[at]),color='#7FA9CC',lw=.6,zorder=1)
q.scatter(*P[h].T,s=52,color=B,zorder=3,edgecolor='white',lw=.8);q.scatter(*X[h].T,s=130,facecolor='none',edgecolor=B,lw=.8,zorder=2)
q.annotate('',X[at],P[at],arrowprops=dict(arrowstyle='-|>',color=R,lw=1.6,shrinkA=4,shrinkB=6),zorder=5)
q.scatter(*P[at],s=60,color=R,zorder=4,edgecolor='white',lw=.8);q.scatter(*X[at],s=95,facecolor='white',edgecolor=R,ls='--',lw=1.3,zorder=4)
q.set_aspect('equal');q.set_xlabel('x (m)');q.set_ylabel('y (m)');L=abs(np.vstack([P,X])).max()+1.6;q.set_xlim(-L,L);q.set_ylim(-L,L)
q.set_title('(a) 12 drones, 22 s after onset',loc='left',fontsize=8.5,color=INK)
q.legend(handles=[Line2D([],[],marker='o',ls='',color=B,ms=5,label='honest drone'),Line2D([],[],marker='o',ls='',color=R,ms=5,label='attacker, true'),Line2D([],[],marker='o',ls='',mfc='white',mec=R,ms=6,label='attacker, from ranges')],frameon=False,fontsize=7,loc='upper center',bbox_to_anchor=(.45,-.2),ncol=3,handletextpad=.1,columnspacing=.8)
q=a[1];N=json.load(open("nav.json"));g=np.arange(-10,30.01,.25)
def med(k,sel):
    V=[]
    for r,o,_,_ in N:
        t=np.array([x[0] for x in o]);v=np.array([x[1] if k else np.sqrt(np.mean(np.square(x[2:]))) for x in o]);V.append(np.interp(g,t,v,left=np.nan,right=np.nan))
    return np.array(V)
A=med(1,0);H=med(0,0)
q.axvspan(-10,0,color='#EEF4FA',lw=0);q.axhline(1,color=MU,lw=.8,ls=(0,(4,3)));q.text(-9.6,1.03,'alert limit used here: 1 m',fontsize=7,color=MU)
q.fill_between(g,np.nanmin(A,0),np.nanmax(A,0),color=R,alpha=.18,lw=0);q.plot(g,np.nanmedian(A,0),color=R,lw=1.8);q.plot(g,np.nanmedian(H,0),color=B,lw=1.8)
q.text(21,1.56,'attacker',color=R,fontsize=8,weight='bold');q.text(19.5,.09,'honest drones',color=B,fontsize=8,weight='bold');q.text(-9.6,.36,'before\nattack',fontsize=7,color=MU)
sm=[]
for n_ in('n6','n12'):
    for r in json.load(open(f'out_{n_}.json')):
        if r['v']=='both_eq2' and r['l1']: sm.append(min(v for v in r['det'].values() if v is not None))
for k,t in enumerate(sm): q.plot(t,np.interp(t,g,np.nanmedian(A,0)),marker='D',ms=5,color=TE,mec='white',mew=.6,ls='',label='first correct declaration (smart attacker)' if k==0 else None)
q.legend(frameon=False,fontsize=7,loc='upper left',bbox_to_anchor=(-.01,.99),handletextpad=.3)
q.set_xlabel('Time after onset (s)');q.set_ylabel('Relative position error (m)');q.set_ylim(0,1.9);q.set_xlim(-10,30);q.set_title('(b) All eight flights',loc='left',fontsize=8.5,color=INK)
f.tight_layout(pad=.4,w_pad=1.5);f.savefig('eval_position_error.pdf');f.savefig('pe.png',dpi=130)
# integrity counts
cross={}
for r,o,_,_ in N:
    t=np.array([x[0] for x in o]);v=np.array([x[1] for x in o]);k=np.ones(20)/20;vs=np.convolve(v,k,'same');cross[r]=float(t[(vs>1)&(t>0)][0])
print(cross)
for n_ in('n6','n12'):
    for v in('naive','both_eq2'):
        for l in(True,False):
            b=late=no=0
            for r in json.load(open(f'out_{n_}.json')):
                if r['v']==v and r['l1']==l:
                    for x in r['det'].values():
                        if x is None: no+=1
                        elif x<=cross[r['run']]: b+=1
                        else: late+=1
            print(n_,v,l,'before 1 m',b,'after',late,'never',no)
