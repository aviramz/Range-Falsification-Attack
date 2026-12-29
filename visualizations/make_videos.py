"""Draw the four videos from the data files in data/ (1280 x 720, 30 fps, MP4 and GIF).
    python make_videos.py              # all videos
    python make_videos.py 2 --still 12 # one frame of video 2 at 12 s, as PNG
Needs numpy, matplotlib and ffmpeg."""
import os,sys,subprocess,numpy as np,matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle,FancyArrowPatch,FancyBboxPatch,Rectangle,RegularPolygon
HERE=os.path.dirname(os.path.abspath(__file__));FPS=30
INK,MU,BLUE,RED,TEAL,ORANGE,PALE,LINE='#1F2A3C','#56647A','#1F6FB2','#C8202F','#12857A','#E07B12','#EEF4FA','#C9D3DF'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Inter','Liberation Sans','DejaVu Sans'],'axes.unicode_minus':False})
def name(i): return 'D%d'%(i+1)
class Stage:
    def __init__(s,title,sub,foot):
        s.f=plt.figure(figsize=(12.8,7.2),dpi=100,facecolor='white');s.bg=s.f.add_axes([0,0,1,1]);s.title,s.sub,s.foot=title,sub,foot
    def frame(s,caption,col,frac,clock):
        b=s.bg;b.cla();b.set_xlim(0,1280);b.set_ylim(720,0);b.axis('off')
        b.text(40,46,s.title,fontsize=21,weight='bold',color=INK,va='center');b.text(40,80,s.sub,fontsize=12.5,color=MU,va='center')
        b.add_patch(FancyBboxPatch((40,618),1200,58,boxstyle='round,pad=0,rounding_size=10',fc=col,ec='none'))
        b.text(640,647,caption,fontsize=16,weight='medium',color='white',ha='center',va='center')
        b.add_patch(Rectangle((40,692),1200,4,fc=LINE,ec='none'));b.add_patch(Rectangle((40,692),1200*frac,4,fc=col,ec='none'))
        b.text(40,708,s.foot,fontsize=8.5,color=MU,va='center');b.text(1240,46,clock,fontsize=17,weight='bold',color=INK,ha='right',va='center')
def arena(f,box,lim):
    a=f.add_axes(box);a.set_xlim(lim[0],lim[1]);a.set_ylim(lim[2],lim[3]);a.set_aspect('equal');a.axis('off');return a
def drone(a,x,y,c,r=.5,label=None,ghost=False,spin=0.,off=None,z=5):
    for k in range(4):
        q=np.pi/4+k*np.pi/2;u,v=x+r*.78*np.cos(q),y+r*.78*np.sin(q)
        a.plot([x,u],[y,v],color=c if ghost else INK,lw=1 if ghost else 2.2,ls=':' if ghost else '-',zorder=z)
        a.add_patch(Circle((u,v),r*.42,fc='white' if ghost else c,ec=c,lw=1.4,ls='--' if ghost else '-',alpha=1 if ghost else .38,zorder=z))
        if not ghost:
            w=spin*(1 if k%2 else -1)+k;a.plot([u-r*.36*np.cos(w),u+r*.36*np.cos(w)],[v-r*.36*np.sin(w),v+r*.36*np.sin(w)],color=c,lw=2,zorder=z+.1,solid_capstyle='round')
    a.add_patch(Circle((x,y),r*.36,fc='white' if ghost else c,ec=c if ghost else 'white',lw=1.4,ls='--' if ghost else '-',zorder=z+.2))
    if label:
        dx,dy=off if off is not None else (0,r*1.75);a.text(x+dx,y+dy,label,color=c,fontsize=11.5,weight='bold',ha='center',va='center',zorder=z+3)
def arrow(a,p,q,c,lw=2,al=1.,ls='-',sh=16,rad=.12,z=3): a.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=9+3*lw,color=c,lw=lw,alpha=al,ls=ls,shrinkA=sh,shrinkB=sh,connectionstyle='arc3,rad=%g'%rad,zorder=z))
def plot(f,box,t0,t1,y1,title,unit):
    a=f.add_axes(box);a.set_xlim(t0,t1);a.set_ylim(0,y1);a.set_title(title,loc='left',fontsize=12.5,color=INK,weight='bold',pad=8)
    for k in('top','right'): a.spines[k].set_visible(False)
    for k in('left','bottom'): a.spines[k].set_color(LINE)
    a.tick_params(colors=MU,labelsize=10,length=0);a.set_ylabel(unit,fontsize=10.5,color=MU);a.grid(axis='y',color='#EDF0F4');a.set_axisbelow(True);return a
def wrap(a): a.set_xlabel('seconds after the lie starts',fontsize=10.5,color=MU)
# ------------------------------------------------------------------ 1: six drones
class V1:
    id='1_one_liar_breaks_the_formation';T=24.
    def __init__(s):
        d=np.load(HERE+'/data/flight_6_drones.npz');s.d={k:d[k] for k in d.files};s.at=int(d['attacker']);s.n=d['true'].shape[1];s.c=d['true'].mean(1)
        p=d['true'];iu=np.triu_indices(s.n,1);D=np.linalg.norm(p[:,:,None]-p[:,None],axis=3);s.D=D;s.near=d['nearest_3d'];s.pair=[(iu[0][k],iu[1][k]) for k in D[:,iu[0],iu[1]].argmin(1)];s.hold=1.8
        s.S=Stage('One drone lies. The formation breaks.','Six drones hold a ring without GPS, using only the distances they measure to each other. %s is compromised.'%name(s.at),'Recorded software-in-the-loop flight with Crazyflie firmware (CrazySim). True positions, seen from above; the camera follows the swarm. Fictitious-point attack, seed 5.')
    def draw(s,u):
        t0,t1=-4.,29.9;t=min(t1,t0+u/(s.T-s.hold)*(t1-t0));d=s.d;k=int(np.searchsorted(d['t'],t).clip(0,len(d['t'])-1));P=d['true'][k]-s.c[k];G=d['est'][k][s.at]-s.c[k];S,f=s.S,s.S.f;at=s.at
        for a in f.axes[1:]: a.remove()
        nd=int(np.sum(d['declared']<=t));lie=np.linalg.norm(G-P[at])
        if t<0: cap,col='Before the attack: all distances are true, and the ring is stable.',BLUE
        elif t<8: cap,col='%s starts to lie. Its distances now describe a place where it is not.'%name(at),RED
        elif t<20.5: cap,col='The others steer by the false position, and the ring deforms.',RED
        elif t<27.4: cap,col='%d of 5 drones now accuse %s. In this experiment, nobody acts on it.'%(nd,name(at)),TEAL
        elif s.near[k]>.3 and t<29.4: cap,col='D1 closes in on D2: the reported distance is still more than 1 m.',RED
        else: cap,col='D1 and D2 come within %.2f m of each other. Real drones would collide.'%s.near[:k+1].min(),RED
        S.frame(cap,col,u/s.T,'%+.1f s'%t)
        a=arena(f,[.03,.155,.55,.72],(-6.6,6.6,-4.8,4.9))
        for i in range(s.n):
            if i!=at: a.plot(*zip(P[i],G),color=RED if t>0 else '#A9C3DB',lw=1.1,alpha=.55 if t>0 else .8,ls='--' if t>0 else '-',zorder=1)
        for i in range(s.n):
            tr=d['true'][max(0,k-120):k+1,i]-s.c[max(0,k-120):k+1];a.plot(tr[:,0],tr[:,1],color=RED if i==at else BLUE,lw=2.5,alpha=.18,zorder=2)
        if t>0 and lie>.25:
            drone(a,*G,RED,.42,ghost=True,z=4);v=G-P[at];w=v/max(lie,1e-6);a.text(*(G+w*1.6),'where %s\nclaims to be'%name(at),color=RED,fontsize=10.5,ha='center',va='center',linespacing=1.2)
        for i in range(s.n):
            r=P[i]/max(np.linalg.norm(P[i]),1e-6);c=RED if i==at else BLUE
            if i!=at and d['declared'][i]<=t: a.add_patch(Circle(P[i],.86,fc=TEAL,ec=TEAL,alpha=.16,zorder=2));a.add_patch(Circle(P[i],.86,fc='none',ec=TEAL,lw=2.2,zorder=4))
            drone(a,*P[i],c,.5,name(i),spin=u*23+i,off=(-r*1.25 if i==at else r*1.3))
        if s.near[k]<.62:
            i,j=s.pair[k];m=(P[i]+P[j])/2;a.add_patch(RegularPolygon(m,12,radius=1.0+.12*np.sin(u*14),fc='#F9C74F',ec=RED,lw=2,alpha=.55,zorder=4.5))
        b=f.axes[0];b.add_patch(Circle((62,596),8,fc=TEAL,ec=TEAL,alpha=.25));b.add_patch(Circle((62,596),8,fc='none',ec=TEAL,lw=2));b.text(78,596,'has accused %s'%name(at),fontsize=11,color=MU,va='center')
        x=d['t'][:k+1];L=np.linalg.norm(d['est'][:,at]-d['true'][:,at],axis=1)
        q=plot(f,[.655,.60,.31,.225],-4,30,2.,'How far %s lies'%name(at),'metres');q.axvspan(-4,0,color=PALE,lw=0);q.plot(x,L[:k+1],color=RED,lw=2.6);q.plot(x[-1],L[k],'o',color=RED,ms=8,mec='white');q.set_xticklabels([])
        q=plot(f,[.655,.255,.31,.225],-4,30,4.,'Distance between the closest two drones','metres');q.axvspan(-4,0,color=PALE,lw=0);q.axhline(.3,color=RED,lw=1.4,ls='--');q.text(-3.5,.42,'collision (0.3 m)',fontsize=10,color=RED);q.plot(x,s.near[:k+1],color=INK,lw=2.6);q.plot(x[-1],s.near[k],'o',color=INK,ms=8,mec='white');wrap(q)
# ------------------------------------------------------------------ 2: twelve drones
class V2:
    id='2_the_lie_that_fits_the_geometry';T=24.
    def __init__(s):
        d=np.load(HERE+'/data/flight_12_drones.npz');s.d={k:d[k] for k in d.files};s.at=int(d['attacker']);s.n=12;s.c=d['true'].mean(1);s.hold=2.
        s.S=Stage('The perfect lie: every distance agrees.','Twelve drones. %s shifts all of its distances so that they fit one false position.'%name(s.at),'Recorded software-in-the-loop flight with Crazyflie firmware (CrazySim). True positions, seen from above; the camera follows the swarm. Smart fictitious-point attack, seed 1.')
    def draw(s,u):
        t0,t1=-4.,30.;t=min(t1,t0+u/(s.T-s.hold)*(t1-t0));d=s.d;k=int(np.searchsorted(d['t'],t).clip(0,len(d['t'])-1));P=d['true'][k]-s.c[k];G=d['est'][k][s.at]-s.c[k];S,f=s.S,s.S.f;at=s.at
        for a in f.axes[1:]: a.remove()
        nd=int(np.sum(d['declared']<=t));lie=np.linalg.norm(G-P[at])
        if t<0: cap,col='Before the attack: the distances give every position correctly.',BLUE
        elif t<9: cap,col='%s begins to drift away from the truth, but only in its reports.'%name(at),RED
        elif t<20.1: cap,col='No distance contradicts another, so the geometry gives no hint of the lie.',RED
        else: cap,col='After 20 s, only %d of 11 drones has noticed. This is the strongest attack in the paper.'%nd,TEAL
        S.frame(cap,col,u/s.T,'%+.1f s'%t);a=arena(f,[.03,.185,.55,.66],(-10.4,10.4,-7.9,7.9))
        for i in range(12):
            if i!=at: a.plot(*zip(P[i],G),color=RED if t>0 else '#A9C3DB',lw=1.2,alpha=.5 if t>0 else .8,zorder=1)
        if t>0 and lie>.3:
            drone(a,*G,RED,.6,ghost=True,z=4);w=G/np.linalg.norm(G);a.text(*(G+w*2.3),'where the\ndistances put %s'%name(at),color=RED,fontsize=10.5,ha='center',va='center',linespacing=1.2)
        for i in range(12):
            r=P[i]/max(np.linalg.norm(P[i]),1e-6)
            if i!=at and d['declared'][i]<=t: a.add_patch(Circle(P[i],1.05,fc=TEAL,ec=TEAL,alpha=.16,zorder=2));a.add_patch(Circle(P[i],1.05,fc='none',ec=TEAL,lw=2.2,zorder=4))
            drone(a,*P[i],RED if i==at else BLUE,.62,name(i),spin=u*23+i,off=(-r*1.45 if i==at else r*1.5))
        b=f.axes[0];b.add_patch(Circle((62,596),8,fc=TEAL,ec=TEAL,alpha=.25));b.add_patch(Circle((62,596),8,fc='none',ec=TEAL,lw=2));b.text(78,596,'has accused %s'%name(at),fontsize=11,color=MU,va='center')
        x=d['t'][:k+1];L=np.linalg.norm(d['est'][:,at]-d['true'][:,at],axis=1)
        q=plot(f,[.655,.60,.31,.225],-4,30,2.,'Error of %s\'s position'%name(at),'metres');q.axvspan(-4,0,color=PALE,lw=0);q.plot(x,L[:k+1],color=RED,lw=2.6);q.plot(x[-1],L[k],'o',color=RED,ms=8,mec='white');q.set_xticklabels([])
        q=plot(f,[.655,.255,.31,.225],-4,30,2.,'Contradiction between the distances','metres');q.axvspan(-4,0,color=PALE,lw=0);q.plot(x,d['fit'][:k+1],color=BLUE,lw=2.6);q.plot(x[-1],d['fit'][k],'o',color=BLUE,ms=8,mec='white');q.text(-3.5,.2,'stays at noise level',fontsize=10,color=BLUE);wrap(q)
# ------------------------------------------------------------------ 3 and 4: accusations in the simulator
def panel(f,box,pos,dec,cy,bad,title,sub,u,lying=False,start=0):
    a=arena(f,box,(-13.6,13.6,-13.8,13.4));n=len(pos);a.add_patch(Circle((0,0),13.2,fc='#F7FAFD',ec=LINE,lw=1,zorder=0))
    ob=[i for i in range(n) if i!=bad];right=wrong=fr=fw=0;E=[]
    for i in ob:
        D={j:dec[i,j] for j in range(n) if 0<=dec[i,j]<=cy};
        if not D: continue
        m=min(D.values());F=[j for j in D if D[j]==m]
        if bad in F and len(F)>1: pass
        elif bad in F: fr+=1
        else: fw+=1
        for j,c in D.items(): E.append((i,j,c,j in F))
    for i,j,c,first in E:
        ok=j==bad and not lying;right+=ok;wrong+=not ok;age=cy-c;w=1+2.2*max(0,1-age/8)
        arrow(a,pos[i],pos[j],TEAL if ok else ORANGE,lw=(1.9 if first else 1.1)*w if len(E)<60 else 1.*w,al=.9 if first and len(E)<60 else .5 if len(E)<60 else .28)
    for i in range(n): drone(a,*pos[i],RED if i==bad else BLUE,.95,name(i) if n<16 else None,spin=u*23+i,off=(0,-1.9))
    return right,wrong,fr,fw,a
class V3:
    id='3_who_accuses_whom';T=22.
    def __init__(s):
        d=np.load(HERE+'/data/accusations.npz');s.d={k:d[k] for k in d.files};s.at=int(d['attacker']);s.hold=3.5
        s.S=Stage('Noticing a lie is one thing. Blaming the right drone is another.','Fifteen drones judge independently. %s lies to three of them. The same attack is judged by two versions of the detector.'%name(s.at),'Simulated run, seed 1 (default staircase attack, 12 m range). Percentages: 20 runs, first accusations, ties excluded. 250 cycles per run; the lie starts at cycle 60.')
    def draw(s,u):
        cy=int(min(249,54+u/(s.T-s.hold)*196));d=s.d;f=s.S.f
        for a in f.axes[1:]: a.remove()
        end=u>s.T-s.hold
        if cy<60: cap,col='Nobody lies yet, and nobody is accused.',BLUE
        elif cy<74: cap,col='%s starts to lie. The drones it lies to notice first.'%name(s.at),RED
        elif not end: cap,col='The others see only that distances disagree. Some blame an honest drone.',ORANGE
        else: cap,col='Over 20 runs, 98% of first accusations are correct without Layer 1, and 64% with it.',TEAL
        s.S.frame(cap,col,u/s.T,'cycle %d'%(cy-60));b=f.axes[0]
        for k,(key,ti,su) in enumerate((('full','All three layers','reference detector'),('no_layer1','Without Layer 1 evidence','the test over time is not counted'))):
            r,w,fr,fw,a=panel(f,[.02+.5*k,.19,.46,.585],d['pos'],d[key],cy,s.at,ti,su,u);x=40+640*k
            b.text(x,122,ti,fontsize=15,weight='bold',color=INK,va='center');b.text(x,146,su,fontsize=11.5,color=MU,va='center')
            b.text(x+350,122,'First accusations',fontsize=11.5,color=MU,va='center');b.text(x+350,147,'%d correct'%fr,fontsize=14,weight='bold',color=TEAL,va='center');b.text(x+455,147,'%d wrong'%fw,fontsize=14,weight='bold',color=ORANGE,va='center')
        b.plot([640,640],[112,596],color=LINE,lw=1)
        for x,c,t in((40,TEAL,'accuses the liar'),(205,ORANGE,'accuses an honest drone')): b.annotate('',(x+34,598),(x,598),arrowprops=dict(arrowstyle='-|>',color=c,lw=2.4));b.text(x+42,598,t,fontsize=11,color=MU,va='center')
        b.text(478,598,'thick: first accusation',fontsize=11,color=MU,va='center')
class V4:
    id='4_one_lying_witness';T=20.
    def __init__(s):
        d=np.load(HERE+'/data/lying_witness.npz');s.d={k:d[k] for k in d.files};s.at=int(d['liar']);s.hold=3.
        s.S=Stage('No distance is false. One witness lies.','A third drone may overhear a measurement and confirm it. What if this witness is the attacker? Here %s adds 4 m to every report.'%name(s.at),'Simulated runs without any falsified distance, seed 1. One witness per measurement. Known weakness of the design, stated in the limitations of the paper.')
    def draw(s,u):
        cy=int(min(115,u/(s.T-s.hold)*115));d=s.d;f=s.S.f
        for a in f.axes[1:]: a.remove()
        N=[int(np.sum((d[k]>=0)&(d[k]<=cy)&(np.arange(15)[:,None]!=s.at)&(np.arange(15)[None]!=s.at))) for k in('honest','lying')]
        if N[1]==0: cap,col='All distances are true. Both swarms start in agreement.',BLUE
        elif N[1]<120: cap,col='Each pair trusts its own measurement, so each drone blames the other.',ORANGE
        elif N[1]<182: cap,col='The accusations spread to pairs all over the swarm.',ORANGE
        else: cap,col='In the end, every honest drone accuses every other. The design needs honest witnesses.',RED
        s.S.frame(cap,col,u/s.T,'cycle %d'%cy);b=f.axes[0]
        for k,(key,ti,su) in enumerate((('honest','All witnesses are honest','nothing happens, as it should'),('lying','%s lies as a witness'%name(s.at),'it falsifies no distance of its own'))):
            dd=d[key].copy();dd[s.at]=-1;dd[:,s.at]=-1;panel(f,[.02+.5*k,.19,.46,.585],d['pos'],dd,cy,s.at if k else -1,ti,su,u,lying=True);x=40+640*k
            b.text(x,122,ti,fontsize=15,weight='bold',color=RED if k else INK,va='center');b.text(x,146,su,fontsize=11.5,color=MU,va='center')
            b.text(x+350,122,'False accusations',fontsize=11.5,color=MU,va='center');b.text(x+350,147,'%d of 182'%N[k],fontsize=15,weight='bold',color=ORANGE if N[k] else TEAL,va='center')
        b.plot([640,640],[112,596],color=LINE,lw=1);b.annotate('',(74,598),(40,598),arrowprops=dict(arrowstyle='-|>',color=ORANGE,lw=2.4));b.text(82,598,'accuses an honest drone',fontsize=11,color=MU,va='center')
V=[V1,V2,V3,V4]
def png(v,u,out): v.draw(u);v.S.f.savefig(out,dpi=100)
def render(v):
    tmp=f'{HERE}/tmp_{v.id}.mp4';out=f'{HERE}/{v.id}.mp4'
    p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgba','-s','1280x720','-r',str(FPS),'-i','-','-c:v','libx264','-crf','20','-preset','medium','-pix_fmt','yuv420p','-movflags','+faststart',tmp],stdin=subprocess.PIPE)
    for k in range(int(v.T*FPS)): v.draw(k/FPS);v.S.f.canvas.draw();p.stdin.write(v.S.f.canvas.buffer_rgba())
    p.stdin.close()
    if p.wait()==0: os.replace(tmp,out)
    subprocess.run(['ffmpeg','-y','-loglevel','error','-i',out,'-vf','fps=10,scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle',f'{HERE}/{v.id}.gif'],check=True);print(v.id,'done',flush=True)
if __name__=='__main__':
    a=sys.argv[1:]
    if '--still' in a: png(V[int(a[0])-1](),float(a[a.index('--still')+1]),f'{HERE}/still_{a[0]}_{a[a.index("--still")+1]}.png')
    else:
        for i in([int(x) for x in a] or range(1,5)): render(V[i-1]())
