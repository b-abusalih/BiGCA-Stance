"""Rebuild the ten journal figures at a 6.4 inch manuscript width."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle, FancyBboxPatch, Polygon
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd
import numpy as np
D=Path(__file__).resolve().parent
OUT=D/'figures'; OUT.mkdir(exist_ok=True)
def read(s,**kw):return pd.read_csv(D/'data'/(s+'.csv'),**kw)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'mathtext.fontset':'dejavusans','svg.fonttype':'none','pdf.fonttype':42,'axes.unicode_minus':True,'axes.linewidth':.8,'lines.solid_capstyle':'round','lines.dash_capstyle':'round','svg.hashsalt':'bigca_2026'})
ink='#142F43';slate='#455F71';rule='#BBCAD2';grid='#DCE5EA';sea='#006B66';ice='#E5F3EF';blue='#275E92';sky='#EAF1F9';clay='#A54625';sand='#FAEBE3';paper='#F4F7F8';grey='#626D79';white='#FFFFFF'
W=464
def start(h):
    global f,a,H
    H=h
    f=plt.figure(figsize=(W/72,H/72),facecolor=white)
    a=f.add_axes([0,0,1,1]);a.axis('off');a.set(xlim=(0,W),ylim=(H,0))
def save(name):
    f.canvas.draw();r=f.canvas.get_renderer()
    for t in a.texts:
        b=t.get_window_extent(r)
        if min(b.x0,b.y0)<-.6 or b.x1>f.bbox.width+.6 or b.y1>f.bbox.height+.6:print(name,'edge',t.get_text(),b.bounds)
    for ext in ['svg','pdf','png']:
        meta={'Date':None} if ext=='svg' else {'CreationDate':None,'ModDate':None} if ext=='pdf' else {}
        f.savefig(OUT/(name+'.'+ext),dpi=400,metadata=meta,facecolor=white)
    plt.close(f)
def txt(x,y,s,size=9,c=ink,b=False,ha='center',**kw):
    return a.text(x,y,s,va='center',ha=ha,fontsize=size,color=c,weight='bold' if b else 'normal',linespacing=1.12,**kw)
def line(x,y,x2,y2,c=rule,l=.8,**kw):
    a.plot([x,x2],[y,y2],color=c,lw=l,**kw)
def arr(x,y,x2,y2,c=slate,l=.95):
    a.add_patch(FancyArrowPatch((x,y),(x2,y2),lw=l,color=c,arrowstyle='-|>',mutation_scale=8,shrinkA=0,shrinkB=.3,joinstyle='round'))
def rect(x,y,w,h,fc=paper,ec='none',lw=.8,rad=0,**kw):
    a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size='+str(rad),fc=fc,ec=ec,lw=lw,**kw) if rad else Rectangle((x,y),w,h,fc=fc,ec=ec,lw=lw,**kw))
def dot(x,y,r,c,edge='none',**kw):a.add_patch(Circle((x,y),r,fc=c,ec=edge,lw=.85,**kw))
def title(x,y,label,t):
    txt(x,y,'('+label+')',10,sea,True,'left');txt(x+22,y,t,10,ink,True,'left')
def box(x,y,w,h,main,sub=None,col=ink,bg=paper,sz=9,ss=8.6):
    rect(x,y,w,h,bg,col,.75,2)
    txt(x+w*.5,y+h*.5-(6.2 if sub else 0),main,sz,col,True)
    if sub: txt(x+w*.5,y+h*.5+6,sub,ss,ink)
def example():
    start(116)
    for x,s in [(2,'Question from the brand'),(253,'Customer reply'),(379,'Service stance')]:
        txt(x,8,s,9.3,ink,True,'left')
    line(2,18,462,18,ink)
    q=['Was the refund processed promptly?','Do you need a copy of the receipt?','Is your refund still overdue?']
    for i,(col,bg,lab) in enumerate(zip([sea,blue,clay],[ice,sky,sand],['Favour','Neutral','Against'])):
        y=35+31*i
        txt(3,y,q[i],9.15,ink,False,'left')
        arr(198,y,226,y,slate)
        rect(229,y-12,128,24,paper,'none',0,2)
        txt(293,y,'“That is correct.”',9.35,slate,style='italic')
        arr(359,y,375,y,slate)
        rect(378,y-12,84,24,bg)
        rect(378,y-12,2.4,24,col)
        txt(420,y,lab,9.3,col,True)
    save('01_refund')
def coverage():
    """All eligible source pairs, using any standalone mention prior to masking."""
    start(94)
    df=read('brand_coverage',index_col=0)
    data=df.loc[['Any handle','No handle'],['Favour','Neutral','Against']].to_numpy(dtype=int)
    counts=np.vstack([data,data.sum(0)])
    assert counts.sum(1).tolist()==[6816,5473,12289]
    palette=[sea,blue,clay]
    txt(2,8,'Customer reply',8.9,ink,True,'left')
    txt(142,8,'Pairs',8.9,ink,True,'right')
    for x,c,t in zip([182,276,371],palette,['Favour','Neutral','Against']):
        rect(x,4.3,7,7,c)
        txt(x+12,8,t,8.65,ink,False,'left')
    line(2,18,462,18,rule)
    for j,values in enumerate(counts):
        yy=[31,53,80][j]
        txt(2,yy,['With a mention','Without a mention','All eligible pairs'][j],9.05,ink,j==2,'left')
        txt(142,yy,f'{values.sum():,}',9.15,ink,j==2,'right')
        pos=155
        for c,freq in zip(palette,values/values.sum()):
            width=307*freq
            rect(pos,yy-8,width-.5,16,c)
            txt(pos+width/2,yy,f'{100*freq:.1f}%',8.5,white,True)
            pos+=width
    line(2,66,462,66,rule,.65)
    save('02_brand_mentions')
def split():
    start(181)
    s=read('source_diagnostics',index_col=0)
    title(2,9,'a','Linked messages');title(185,9,'b','Allocation of source pairs')
    line(2,20,461,20,rule)
    line(172,27,172,176,rule)
    txt(34,35,'Brand',8.7,blue,True);txt(131,35,'Reply',8.7,sea,True)
    rect(5,48,157,89,'#F5F9FB','#A8BFCD',.8,5,zorder=0.7,linestyle=(0,(3,2)))
    for y,z in [(72,63),(72,92.5),(113,92.5),(113,122)]:line(34,y,131,z,slate,1.25,zorder=1.15)
    for i,y in enumerate([72,113]):
        rect(22,y-9,24,18,sky,blue,.9,1.8,zorder=2);txt(34,y,'B'+str(i+1),9,blue,True)
    for i,y in enumerate([63,92.5,122]):
        dot(131,y,10.4,sea if i==1 else ice,sea,zorder=2)
        txt(131,y,'R'+str(i+1),8.4,white if i==1 else sea,True)
    txt(84,151,'R2 links B1 and B2.',8.65,ink)
    txt(84,165,'All four pairs stay together.',8.65,ink)
    total=s.components.sum()
    txt(186,36,f'{total:,} components',9.1,ink,True,'left')
    txt(459,36,f'{s.rows.sum():,} pairs',9.1,ink,True,'right')
    x=186
    for j,part in enumerate(['train','validation','test']):
        n=s.loc[part,'components'];w=273*n/total
        col=[blue,slate,sea][j]
        rect(x,49,w-1,23,col)
        txt(x+(w-1)*.5,60.5,f'{n/total:.0%}',8.8,white,True)
        x+=w
    for x,sn in [(200,'Partition'),(375,'Components'),(459,'Pairs')]:
        txt(x,88,sn,8.35,slate,True,'left' if x==200 else 'right')
    line(186,98,459,98,rule)
    for i,k in enumerate(['train','validation','test']):
        y=110+21*i;col=[blue,slate,sea][i]
        rect(186,y-4,8,8,col)
        txt(200,y,['Training','Validation','Test'][i],9.1,ink,False,'left')
        for col,x in [('components',375),('rows',459)]:txt(x,y,f'{s.loc[k,col]:,}',9.1,ink,False,'right')
    line(186,164,459,164,rule)
    txt(186,174,'Bar widths represent the share of components.',8.35,slate,False,'left')
    save('03_components')
def model():
    """A trace through a fitted alignment cell. Plot coordinates in points at print size."""
    start(547)
    P=np.loadtxt(D/'data/token_reply.csv',delimiter=',')
    Q=np.loadtxt(D/'data/token_brand.csv',delimiter=',')
    G=read('gate_21')
    assert P.shape==Q.T.shape==(28,16)
    assert np.allclose(P.sum(1),1) and np.allclose(Q.sum(1),1)
    assert np.allclose(G.G*G.C+(1-G.G)*G.X,G.U)
    teal='#00665F';navy='#153447';brown='#A54113';light='#B3C6CD'
    def panel(y,index,t,eqs):
        title(2,y,index,t);txt(461,y,eqs,8.65,slate,False,'right')
        line(2,y+10,462,y+10,light,.74)
    def sym(x,y,s,r=7.3,colour=navy):
        dot(x,y,r,white,colour,zorder=3)
        txt(x,y,s,10.4,colour,zorder=4)
    def path(pts,c=slate,z=.85,arrow=True):
        for (x,y),(u,vv) in zip(pts[:-1],pts[1:]):
            if (u,vv)==pts[-1] and arrow:arr(x,y,u,vv,c,z)
            else:line(x,y,u,vv,c,z)
    def block(x,y,w,s):
        rect(x,y-8.4,w,16.8,white,slate,.78)
        txt(x+w*.5,y,s,8.8,ink)
    panel(8,'a','Shared encoding and bidirectional alignment','Eqs. (1)–(2)')
    for y,lab,symb,k in [(45,'Customer reply','R',28),(80,'Brand message','B',16)]:
        txt(2,y,lab,9.2,navy,False,'left')
        arr(80,y,94,y)
        txt(106,y,r'$E_{'+symb+'}$',10.4,teal,True)
        arr(116,y,139,y)
        dot(124,y,1.5,slate)
        path([(124,y),(124,y-15),(236,y-15),(236,y-7.6)])
        block(140,y,77,'Conv₃ + ReLU')
        arr(217,y,228.6,y);sym(236,y,'+')
        arr(243.6,y,256,y)
        txt(261,y,r'$H_{'+symb+'}$',10.2,teal,False,'left')
        txt(282,y,f'{k} × 32',8.6,slate,False,'left')
    path([(323,45),(340,45),(340,80),(323,80)],arrow=False)
    dot(340,62.5,1.6,slate);arr(340,62.5,356,62.5)
    txt(409,48,'Token similarities',8.8,slate)
    txt(409,66,r'$S=H_R H_B^{\mathsf{T}}/\sqrt{32}$',11,navy)
    path([(409,78),(409,96),(120,96),(120,105)])
    dot(350,96,1.5,slate);arr(350,96,350,105)
    # Both directions in a common coordinate system. The reply query matrix is transposed for display.
    cm=LinearSegmentedColormap.from_list('alignment',['#F1F6F5','#ACD9D1','#50ACA0','#087871','#063D40'],N=256)
    for x0,M,head,op,pr,sub in [(39,P.T,'Reply queries','column',P[20,13],r'$A_R=P_R\,H_B$'),(270,Q,'Brand queries','row',Q[13,20],r'$A_B=P_B\,H_R$')]:
        ww=177.8;hh=85.6
        y0=140;dx=ww/28;dy=hh/16
        txt(x0-11,115,head,9.15,navy,True,'left')
        txt(x0+ww+2,115,'↓  by column' if op=='column' else '→  by row',8.6,teal,False,'right')
        txt(x0+ww/2,129,'Reply position',8.3,slate)
        txt(x0-30,y0+hh/2,'Brand position',8.3,slate,rotation=90)
        for j in [1,7,14,21,28]:
            x=x0+dx*(j-.5)
            txt(x,y0+hh+8.5,str(j),8.1,brown if j==21 else slate,j==21)
        for j in [1,4,8,12,16]:
            yy=y0+dy*(j-.5)
            txt(x0-6,yy,str(j),8.1,slate,False,'right')
        for ii,row in enumerate(M):
            for jj,prop in enumerate(row):
                rect(x0+dx*jj,y0+dy*ii,dx+.04,dy+.04,cm(float(prop)))
        for j in range(1,28):line(x0+dx*j,y0,x0+dx*j,y0+hh,white,.26,alpha=.85)
        for j in range(1,16):line(x0,y0+dy*j,x0+ww,y0+dy*j,white,.26,alpha=.85)
        rect(x0,y0,ww,hh,'none',light,.58)
        xx=x0+dx*20;yy=y0+dy*13
        rect(xx-.5,yy-.5,dx+1,dy+1,'none',brown,1.1,zorder=4)
        path([(xx+dx+1,yy+dy/2),(x0+ww+6,yy+dy/2),(x0+ww+6,251),(x0+ww-3,251)],brown,.83)
        txt(x0+ww-7,251,f'{pr:.3f}',9.15,brown,True,'right')
        txt(x0-2,251,sub,10,navy,False,'left')
    txt(3,271,'Attention weight',8.4,slate,False,'left')
    for j in range(112):rect(98+j*.94,268,1,6,cm(j/111))
    txt(92,271,'0',8,slate);txt(210,271,'1',8,slate)
    rect(244,267.6,6.8,6.8,'none',brown,1.05)
    txt(256,271,'Reply token 21 and brand token 14',8.25,slate,False,'left')
    panel(292,'b','Feature selection in the shared gate','Eqs. (3)–(5)')
    txt(3,327,r'$X$',10.8,teal,True,'left');txt(3,355,r'$A$',10.8,teal,True,'left')
    path([(16,327),(27,327),(27,341),(41,341)])
    path([(16,355),(27,355),(27,341)],arrow=False)
    dot(21,327,1.45,slate);path([(21,327),(21,311),(319,311),(319,318)])
    txt(104,332,'Local comparison',8.2,slate)
    txt(104,347,r'$[X,\ A,\ X-A,\ X\odot A]$',9.9,navy)
    path([(164,341),(181,341),(181,326),(195,326)])
    path([(181,341),(181,356),(195,356)]);dot(181,341,1.45,slate)
    txt(174,332,r'$Z$',9.0,slate)
    block(196,326,67,'Linear + σ');block(196,356,67,'Linear + tanh')
    arr(263,326,311,326);arr(263,356,311,356)
    txt(273,318.5,r'$G$',9,teal)
    txt(274,348.5,r'$C$',9,teal)
    dot(284,326,1.48,teal);path([(284,326),(284,343),(319,343),(319,348.3)],teal)
    txt(302,319,r'$1-G$',8.4,navy)
    sym(319,326,'⊙');sym(319,356,'⊙')
    path([(326.3,326),(356,326),(356,333.2)])
    path([(326.3,356),(356,356),(356,348.8)])
    sym(356,341,'+')
    arr(364,341,386,341);txt(375,332,r'$U$',9.8,teal)
    txt(425,335,'Masked mean',8.9,navy)
    txt(425,349,r'$r$  or  $b$',9.7,teal)
    # Actual coefficients in the twenty-first query. Restrict labels to the two extremes.
    low=int(G.G.idxmin());high=int(G.G.idxmax())
    txt(2,384,'Gate at reply',8.5,slate,False,'left');txt(2,396,'position 21',8.5,navy,True,'left')
    x0=98;bw=10.23;y0=407
    for lev in [0,.5,1]:
        yy=y0-29*lev
        line(x0,yy,x0+32*bw,yy,light if lev==0 else grid,.6)
        txt(x0-6,yy,('%g'%lev),7.8,slate,False,'right')
    for i,coeff in enumerate(G.G.values):
        xx=x0+(i+.5)*bw
        rect(xx-3.1,y0-29*coeff,6.2,29*coeff,brown if i in (low,high) else teal)
        if i in (0,7,14,23,31):txt(xx,y0+8.5,str(i+1),8.0,slate)
        if i in (high,low):
            yy=y0-29*coeff
            dot(xx,yy,1.65,brown)
            if i==high:txt(xx+6.3,yy-4.0,f'{coeff:.3f}',8.0,brown,True,'left',bbox=dict(facecolor='white',edgecolor='none',pad=.12))
            else:
                path([(xx,yy),(xx+8,yy-8),(xx+13,yy-8)],brown,.72,False)
                txt(xx+15,yy-8,f'{coeff:.3f}',8.1,brown,True,'left')
    txt(264,426,'Feature channel',8.4,slate)
    panel(444,'c','Pair representation and classification','Eqs. (5)–(7)')
    for i,formula in enumerate([r'$r$',r'$b$',r'$r-b$',r'$r\odot b$']):
        x=3+37.6*i
        rect(x,470,37.6,18,ice if i%2==0 else '#F1F6F5',teal,.64)
        txt(x+18.8,479,formula,10,teal)
    txt(78,500,r'$v$   ·   128 features',8.7,slate)
    arr(155,479,174,479)
    txt(223,479,'Dense + ReLU',9.1,navy,True)
    txt(223,500,'32 units',8.65,slate)
    arr(269,479,288,479)
    txt(319,479,'Softmax',9.1,navy,True)
    txt(319,500,'3 classes',8.65,slate)
    arr(351,479,370,479)
    txt(417,479,'Mean of 10 fits',9.05,navy,True)
    txt(417,500,r'$p^{*}$',10,teal)
    path([(417,507),(417,514)])
    arr(389,526,349,526)
    txt(2,526,'Reply and paired SVM scores',8.95,navy,False,'left')
    arr(142,526,165,526)
    txt(260,526,'Additive calibration and softmax',8.85,navy,True)
    txt(417,526,'Scaled log',8.85,slate)
    txt(260,541,'Favour   /   Neutral   /   Against',8.6,teal)
    save('04_architecture')
def mark(x,y,kind,c,r=4,**kw):
    a.plot([x],[y],marker=kind,mec=c,mfc=c,ms=r,ls='none',zorder=4,**kw)
def training():
    start(185)
    title(2,9,'a','Mean validation macro-F1 (%)')
    title(251,9,'b','Checkpoint selection')
    line(2,21,462,21);line(242,28,242,182)
    log=read('training')
    means=log.groupby(['model','epoch']).val_f1.mean().unstack()*100
    freq=log.query('selected==1').groupby(['model','epoch']).size().unstack(fill_value=0)
    xp=32+np.arange(6)*37
    Y=lambda v:148-(v-91)*28
    for v in range(91,96):
        txt(24,Y(v),str(v),8.4,slate,False,'right')
        line(31,Y(v),220,Y(v),grid,.75)
    for j,x in enumerate(xp):
        txt(x,160,str(j+1),8.4,slate)
    txt(124,176,'Training epoch',8.9,slate)
    models=['reply','pool','full']
    labels=['Reply CNN','Pooled CNN','BiGCA']
    colours=[clay,blue,sea]
    for i,(m,c,shape) in enumerate(zip(models,colours,['^','s','o'])):
        ys=Y(means.loc[m].values)
        a.plot(xp,ys,color=c,lw=1.45,ls=['--',':','-'][i],zorder=2)
        for x,y in zip(xp,ys):mark(x,y,shape,c,4)
        y=59+33*i
        mark(257,y,shape,c,4.8);txt(266,y,labels[i],8.35,c,True,'left')
        for j,n in enumerate(freq.loc[m].to_numpy()):
            x=330+j*22
            rect(x,y-12,21,24,grid if n==0 else c,alpha=1 if n==0 else .12+.88*n/7)
            txt(x+10.5,y,str(n),9.3,white if n>=5 else ink,n>0)
    for j in range(6):txt(340.5+j*22,36,str(j+1),8.4,slate)
    txt(355,152,'Each row contains ten fitted networks.',8.4,slate)
    txt(355,166,'Columns identify the selected epoch.',8.4,slate)
    save('05_validation')
def fits():
    start(170)
    s=read('individual_fits');v=read('performance',index_col=0)
    X=lambda val:93+(val-89.5)*70
    for j,(sym,lab) in enumerate([('o','Single fit'),('|','Mean of 10 scores'),('D','Ensemble score')]):
        x=[6,122,307][j]
        if j==0:dot(x,10,2.5,white,slate,zorder=4)
        elif j==1:line(x,4,x,16,ink,2)
        else:mark(x,10,'D',sea,5.6)
        txt(x+10,10,lab,8.9,ink,False,'left')
    line(2,23,462,23,rule)
    for j,lab in enumerate(['Mean','Ensemble']):txt(375+j*60,36,lab,8.3,slate,True)
    for val in [90,91,92,93]:
        x=X(val);line(x,36,x,137,grid,.75);txt(x,146,str(val),8.5,slate)
    txt(215,162,'Test macro-F1 (%)',9,slate)
    for i,m in enumerate(['Reply CNN','Pooled CNN','BiGCA']):
        y=53+33*i
        txt(2,y,m,9,ink,True,'left')
        u=s.loc[s.model==m,'f1'].values*100
        avg=u.mean();ens=v.loc[m,'f1']*100
        line(93,y,338,y,grid,.75)
        line(X(avg),y,X(ens),y,sea,1.4)
        points=[]
        for val in sorted(u):
            x=X(val)
            for off in [0,-6,6,-12,12]:
                if all(np.hypot(x-x0,off-y0)>5.9 for x0,y0 in points):break
            points.append((x,off));dot(x,y+off,2.6,white,slate,zorder=3)
        line(X(avg),y-9,X(avg),y+9,ink,1.8,zorder=2.4)
        mark(X(ens),y,'D',sea,5.6)
        txt(375,y,f'{avg:.2f}',9.3,ink)
        txt(435,y,f'{ens:.2f}',9.3,sea,True)
    save('06_individual_fits')
def intervals():
    start(170)
    data=read('differences').query("left=='Calibrated BiGCA' and metric=='f1'").set_index('right')
    names=['Calibrated reply CNN','Calibrated pooled CNN','Lexical calibration','Paired SVM','BiGCA']
    X=lambda v:189+v*85
    for x,lab,ha in [(2,'Comparator','left'),(217,'Difference in macro-F1','center'),(333,'Estimate','center'),(418,'95% interval','center')]:
        txt(x,9,lab,8.9,ink,True,ha)
    line(2,21,462,21,rule)
    rect(0,72,464,23,paper)
    for v in [-.5,0,.5,1.0]:
        x=X(v);line(x,26,x,139,slate if v==0 else grid,1.05 if v==0 else .7)
        txt(x,149,str(v).replace('-','−'),8.65,slate)
    txt(217,163,'Percentage points',8.5,slate)
    fmt=lambda x:('%+.3f'%x).replace('-','−')
    for i,name in enumerate(names):
        t=data.loc[name]*100;y=37+i*23
        txt(2,y,'Uncalibrated BiGCA' if name=='BiGCA' else name,8.85,ink,False,'left')
        c=sea if t.delta>0 else clay
        line(X(t.lower),y,X(t.upper),y,c,1.45,zorder=3)
        for u in [t.lower,t.upper]:line(X(u),y-3.6,X(u),y+3.6,c,1)
        mark(X(t.delta),y,'o' if c==sea else 'D',c,5.1)
        txt(333,y,fmt(t.delta),8.95,c,True)
        txt(418,y,'['+fmt(t.lower)+', '+fmt(t.upper)+']',8.55)
    save('07_paired_intervals')
def decisions():
    start(195)
    v=read('paired_decisions').query("left=='Calibrated BiGCA' and right=='Lexical calibration'").iloc[0]
    d=read('changes')
    n=int(v.both_correct+v.both_wrong+v.left_only+v.right_only)
    assert n==2427 and int(v.disagree)==7
    txt(2,10,f'{n:,} test pairs',10.2,ink,True,'left')
    txt(241,10,f'{n-v.disagree:,} identical decisions',9.45,slate)
    txt(462,10,'7 changed decisions',9.45,ink,True,'right')
    line(2,22,462,22,rule)
    for i,(label,sub,c,bg,w,x) in enumerate([('2 errors corrected','Both replies opposed the service.',sea,ice,151,2),('4 new errors','All four were neutral.',clay,sand,180,161),('1 error remains','Both were incorrect.',slate,paper,113,349)]):
        rect(x,32,w,142,bg)
        rect(x,32,w,2,c)
        txt(x+w/2,47,label,9.65,c,True)
        txt(x+w/2,62,sub,7.95,ink)
    assert v.left_only==2 and v.right_only==4 and sorted(d.pairs)==[1,1,2,3]
    for x,j,count,width,col in [(77.5,0,2,44,sea),(201,1,1,23,clay),(288,2,3,23,clay),(405.5,3,1,20,slate)]:
        lab=['Favour','Neutral','Against']
        row=d.query(["direction=='recovered'","direction=='lost' and pairs==1","direction=='lost' and pairs==3","direction=='both wrong'"][j]).iloc[0]
        assert count==row.pairs
        txt(x,83,lab[row['Lexical calibration']],9,ink,True)
        for o in range(count):
            dx=(o-(count-1)/2)*width
            arr(x+dx,94,x+dx,118,col,1.4)
        txt(x,129,lab[row['Calibrated BiGCA']],9,col,True)
        txt(x,148,str(count)+' pair'+('s' if count!=1 else ''),8.7,ink,True)
        txt(x,162,['Two different replies','One enquiry','Same reply','Neutral reply'][j],8.05,slate)
    txt(232,186,'Arrows run from lexical calibration to calibrated BiGCA. Each arrow represents one pair.',8.65,slate)
    save('08_changed_decisions')
def matrices():
    start(198)
    cf=read('confusion')
    cmap=LinearSegmentedColormap.from_list('frac',['#F0F5F7','#C7E4E2','#76B8B1','#247F7A','#004B4C'])
    for j,m in enumerate(['BiGCA','Calibrated BiGCA']):
        x=2+j*236
        title(x,9,'ab'[j],'BiGCA' if j==0 else m)
        line(x,20,x+222,20)
        vals=cf.loc[cf.model==m,['Favour','Neutral','Against']].to_numpy()
        pct=vals/vals.sum(1)[:,None]*100
        txt(x+139,32,'Predicted stance',8.4,slate)
        txt(x,48,'Source',8.35,slate,True,'left')
        for k,label in enumerate(['Favour','Neutral','Against']):
            txt(x+80+k*57,48,label,8.6,ink,True)
            txt(x,78+k*42,label,8.6,ink,True,'left')
        for r in range(3):
            for k in range(3):
                cx,cy=x+80+57*k,78+r*42
                pctval=pct[r,k]
                rect(cx-28,cy-20.5,56,41,cmap((pctval/100)**.61))
                c=white if pctval>=65 else ink
                txt(cx,cy-5.4,str(vals[r,k]),11.3,c,True)
                txt(cx,cy+8.1,'%.1f%%'%pctval,8.5,c)
    txt(232,192,'Cells show the number of pairs and the percentage within the source class.',8.5,slate)
    save('09_confusion')
def attention():
    start(341)
    cmap=LinearSegmentedColormap.from_list('att',['#F2F6FA','#BCDDE1','#68A9B2','#1F7482','#003E53'])
    for j,q in enumerate(['rb','br']):
        att=read('attention_'+q,index_col=0)
        x=2+236*j
        title(x,9,'ab'[j],['Reply to brand','Brand to reply'][j])
        line(x,19,x+223,19)
        clabels=[['Hello','Issue','Loan','DM','End'],['Hello','Ask','Dept.','Place','Close']][j]
        for k,n in enumerate(clabels):txt(x+74+k*33,32,n,8.0,slate,True)
        for k,lab in enumerate(att.index):txt(x,52.5+23*k,lab,8.1,ink,True,'left')
        for r in range(5):
            for c in range(5):
                val=att.iat[r,c]*100;cx=x+74+c*33;cy=52.5+r*23
                rect(cx-16,cy-11,32,22,cmap(val/55))
                txt(cx,cy,f'{val:.1f}',8.5,white if val>=33 else ink, val>=40)
    txt(232,170,'Each row allocates 100% of its attention across the five parts of the other message.',8.6,slate)
    title(2,190,'c','Class probabilities for the same enquiry')
    line(2,201,462,201)
    df=read('example',index_col=0)
    colours=[sea,blue,clay]
    for j,lab in enumerate(df.columns):
        txt(156+89*j,216,lab,8.65,colours[j],True)
    txt(2,216,'Classifier',8.65,slate,True,'left');txt(424,216,'Prediction',8.65,slate,True)
    for i,(label,row) in enumerate(df.iterrows()):
        y=234+i*25
        txt(2,y,label,8.7,ink,False,'left')
        for j,val in enumerate(row):
            x=117+89*j;rect(x,y-3.8,42,7.6,grid);rect(x,y-3.8,42*val,7.6,colours[j])
            txt(x+80,y,f'{val*100:.1f}%',8.5,ink,val==row.max(),'right')
        txt(424,y,row.idxmax(),9,colours[row.argmax()],True)
    line(2,321,462,321)
    txt(232,333,'The source label is neutral. Each background bar spans 0 to 100%.',8.7,slate)
    save('10_loan_enquiry')
if __name__=='__main__':
    example();coverage();split();model();training();fits();intervals();decisions();matrices();attention()
