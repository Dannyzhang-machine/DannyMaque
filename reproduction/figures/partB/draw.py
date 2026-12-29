"""Figure 4. Run python draw.py en for the paper, python draw.py for Chinese.
Default: moving-window cell percentages for the two left channels
(0.02 payoff bins, 5 adjoining 0.5 percentage-point columns of 450 draws each).
Colour scale is non-linear in %; both channels use identical values.
The b plot uses the existing binned estimates and 95% intervals without refitting.
In b, outer groups are open ended and linked only by dashed guides.
"""
from pathlib import Path
import json, sys
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mc
import matplotlib.patheffects as pe
import numpy as np

OUT = Path(__file__).resolve().parent
SOURCE = OUT
EN = 'en' in sys.argv[1:]
def t(zh, en):
    return en if EN else zh
rc = {
    'font.family':'Arial' if EN else 'Microsoft YaHei','mathtext.fontset':'stix','font.size':7.2,
    'text.color':'#1b2440', 'axes.edgecolor':'#8495ab','axes.linewidth':.52,
    'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':True,
    'xtick.labelsize':6.4,'ytick.labelsize':6.4,'xtick.major.size':2.2,'ytick.major.size':2.2,
    'xtick.major.pad':2.1,'ytick.major.pad':2.1,'xtick.major.width':.5,'ytick.major.width':.5,
    'xtick.color':'#8495ab','ytick.color':'#8495ab','xtick.labelcolor':'#1b2440',
    'ytick.labelcolor':'#1b2440','pdf.fonttype':42,'axes.axisbelow':True,
    'lines.solid_capstyle':'round','lines.solid_joinstyle':'round'
}
mpl.rcParams.update(rc)
W,H=448,226
fig=plt.figure(figsize=(W/72,H/72),dpi=400,facecolor="white")
LEFT, WIDTH, RLEFT, RW = 32,194,301,142
def area(x,y,w,h):
    return fig.add_axes((x/W,y/H,w/W,h/H))
def label(x,y,t,size=7.2,ha='center',**opts):
    return fig.text(x/W,y/H,t,va='center',ha=ha,fontsize=size,**opts)
def blend(hue, frac):
    return 1.-(1.-np.array(mc.to_rgb(hue)))*frac

INK='#30465A'
PINK,BLUE,YELLOW='#F074A7','#428AF8','#E8B705'
APRICOT,JADE='#FF963C','#0CC290'
WARM,COOL='#EF7A1E','#009E80'
def smoothed(v):
    # Five-bin running average and endpoint treatment.
    q=np.pad(v,((2,2),*[(0,0)]*(v.ndim-1)),mode='edge')
    return sum(w*q[i:i+len(v)] for i,w in enumerate((.1,.2,.4,.2,.1)))
def ext(v):
    return np.concatenate((v[:1],v,v[-1:]+.4*(v[-1:]-v[-2:-1])))
def guide(ax, last=False):
    ax.set_xlim(0,.5)
    ticks=[0,.05,.10,.20,.30,.40,.50]
    ax.set_xticks(ticks,labels=['0','5','10','20','30','40','50%'] if last else ['']*len(ticks))
    if not last:
        ax.tick_params(axis="x",length=0)
        ax.spines['bottom'].set_visible(False)
    ax.axvline(.05,ls=(0,(3.1,2.8)),lw=.60,c='#7C879A',zorder=8)
def baseline(ax):
    ax.axhline(0,ls=(0,(3.2,2.9)),lw=.5,color='#A8B5C4',zorder=0)

R=np.load(SOURCE/'river.npz')
N=np.load(SOURCE/'signal.npz')
Q=np.load(SOURCE/'stretches.npz')
fits=json.loads((SOURCE/'stretches.json').read_text(encoding="utf-8"))['slope']
xs=np.r_[0,R["x"],.5]
rms=ext(smoothed(R['gap']))

# a. The changed choices are stacked. Same quantiles and smoothing as the manuscript.
for x,y,panel in ((4,218,'a'),(263,218,'b'),(263,108,'c')):
    label(x,y,panel,9.5,'left',weight='bold',color='#1b2440')
a=area(LEFT,165,WIDTH,46)
moved=smoothed(R['flip'])*100
lo=np.zeros(xs.size)
for col,hue,weight in ((1,PINK,.35),(0,BLUE,.33),(2,YELLOW,.58)):
    y=np.r_[0,ext(moved[:,col])[1:]]
    a.fill_between(xs,lo,lo+y,color=blend(hue,weight),linewidth=0,zorder=2)
    lo+=y
    a.plot(xs,lo,lw=.86,color=hue,zorder=3)
a.set(ylim=(0,50),yticks=[0,20,40],yticklabels=['0','20','40%'])
guide(a)
label(7.3,188,t('首选改变','Choice changed'),6.65,rotation=90)
# The two color bars give local percentages on the same scale.
samples=np.load(SOURCE/'cloud.npz')
bar_x=234
for i,(name,hue) in enumerate((('other',APRICOT),('same',JADE))):
    ax=area(LEFT,95-i*67,WIDTH,62)
    bands=smoothed(R[name])
    # Use the 45,000 saved plot observations per comparison, evenly sampled in x.
    xedges=np.linspace(0,.5,101)
    yedges=np.linspace(-.61,.61,62)
    counts=np.histogram2d(samples['p'],samples[name],(xedges,yedges))[0].T
    totals=np.histogram(samples['p'],xedges)[0]
    assert np.all(totals==450)
    # Five adjoining columns pooled (2.5 percentage points; truncated at the edges).
    window=np.ones(5)
    prop=100*np.array([np.convolve(row,window,'same') for row in counts])/np.convolve(totals,window,'same')[None,:]
    stops=(['#FFFFFF','#FFFAF0','#FFECCF','#FFD59C','#FFB262','#FF9237','#BE560A'] if not i else
           ['#FFFFFF','#F5FFFC','#D4F7EB','#A8EED9','#68DFBE','#16C39C','#007D6F'])
    F=lambda a: np.log1p(a/.4)/np.log1p(100/.4)
    cmap=mc.LinearSegmentedColormap.from_list("share",list(zip(F(np.array([0,.22,.75,2,5,16,100])),stops)),N=512)
    ax.imshow(F(prop),cmap=cmap,vmin=0,vmax=1,aspect='auto',extent=(0,.5,-.61,.61),
              origin='lower',interpolation='nearest',zorder=1)
    key=area(bar_x+i*4.6,42,3.9,100)
    key.imshow(np.linspace(0,1,1000)[:,None],cmap=cmap,vmin=0,vmax=1,aspect='auto',
               extent=(0,1,0,1),origin='lower',interpolation='bilinear')
    for tick in (0,.5,1,2,5,10,25,50,100):
        key.axhline(F(tick),lw=.37,color='white')
    key.set_axis_off()
    for j in [2,-3]:
        ax.plot(xs,ext(bands[:,j]),color=hue,lw=.77,zorder=4)
    for s in (1,-1):
        ax.plot(xs,s*rms,color=INK,lw=.57,zorder=5,
                path_effects=[pe.Stroke(linewidth=1.04,foreground='white',alpha=.84),pe.Normal()])
    ax.set(ylim=(-.6,.6),yticks=[-.4,0,.4],yticklabels=['−0.4','0','0.4'])
    guide(ax, i==1)
label(244.2,151.5,t('占比 (%)','Share (%)'),size=6.6,color=INK)
for tick in (0,.5,1,2,5,10,25,50,100):
    label(245.5,42+100*F(tick),str(tick),size=6.35,ha='left',color=INK)
label(7.3,92.9,t('收益差','Payoff difference'),rotation=90)
label(LEFT+WIDTH/2,7.6,t('次选概率','Second-choice probability'))

# b. Each open circle is a bin mean, not a model prediction.
b=area(RLEFT,137,RW,74)
baseline(b)
# A pair of narrow rugs shows how estimates concentrate near zero.
for key,edge,cy in [('same',COOL,-.306),('match',WARM,-.342)]:
    xi=N[key][0,::3]
    b.vlines(xi,cy-.0085,cy+.0085,lw=.32,alpha=.17,colors=edge,zorder=1,rasterized=True)
for i,(name,hue,edge) in enumerate([('match',APRICOT,WARM),('same',JADE,COOL)]):
    x,y,l,h,count=N['curve_'+name].T
    b.fill_between(x[1:-1],l[1:-1],h[1:-1],color=hue,alpha=.22,lw=0,zorder=3)
    b.plot(x[1:-1],y[1:-1],c=edge,lw=1.15,zorder=4)
    ends=np.array([0,len(x)-1])
    for section in [slice(None,2),slice(-2,None)]:
        b.plot(x[section],y[section],color=edge,lw=.75,alpha=.7,ls=(0,(2.2,2.1)),zorder=3.5)
    b.errorbar(x[ends],y[ends],yerr=[y[ends]-l[ends],h[ends]-y[ends]],fmt='none',
               capsize=2.3,c=edge,elinewidth=.85,capthick=.75,zorder=4)
    b.scatter(x,y,s=8,facecolor='white',linewidth=.87,edgecolor=edge,zorder=5+i)
b.set(xlim=(-.8,.8),ylim=(-.36,.36),xticks=[-.5,0,.5],yticks=[-.2,0,.2],
      xticklabels=['−0.5','0','0.5'],yticklabels=['−0.2','0','0.2'])
label(RLEFT+RW/2,117.0,t('估计的收益差','Estimated payoff gap'))
label(276.8,174,t('新牌山上的收益差','Gap on fresh walls'),rotation=90)

# c. Saved within-run checkpoint pairs, and previously estimated slopes through zero.
c=area(RLEFT,28,RW,73)
baseline(c)
same=np.isin(Q['run'],['L0','L0b','sym'])
for name,idx,hue,edge,hi in [('same',same,JADE,COOL,14.),('match',~same,APRICOT,WARM,16.5)]:
    slope,ll,hh=.01*np.asarray(fits[name])
    x=np.array([0.,hi])
    shared=name=='same'
    vx,vy=100*Q['moved_all'][idx],1e4*Q['gain_all'][idx]
    assert len(vx)==(630 if shared else 11)
    c.fill_between(x,ll*x,hh*x,color=hue,alpha=.165 if shared else .196,lw=0,zorder=1)
    c.plot(x,slope*x,c=edge,lw=1.04 if shared else .96,zorder=3)
    if shared:
        dots=c.scatter(vx,vy,s=2.8,color=blend(hue,.66),alpha=.66,
                       linewidth=.17,edgecolor='white',zorder=2)
    else:
        dots=c.scatter(vx,vy,s=7.9,facecolor=WARM,edgecolor='white',
                       linewidth=.39,zorder=5)
    np.testing.assert_array_equal(dots.get_offsets(),np.column_stack([vx,vy]))
c.set(xlim=(0,17),ylim=(-1.6,4.2),xticks=[0,5,10,15],xticklabels=['0','5','10','15%'],yticks=[0,2,4])
label(RLEFT+RW/2,7.6,t('动作偏好变化','Change in preference'))
label(276.8,64.5,t(r'收益增量 ($10^{-4}$)', r'Payoff gain ($10^{-4}$)'),rotation=90)

fig.canvas.draw()
rend=fig.canvas.get_renderer()
seen=[]
for o in fig.findobj(mpl.text.Text):
    if not (o.get_visible() and o.get_text().strip()): continue
    box=o.get_window_extent(rend)
    if box.x0 < -1 or box.x1>fig.bbox.width+1 or box.y0< -1 or box.y1>fig.bbox.height+1:
        print('outside',repr(o.get_text()))
    for s,q in seen:
        if min(box.x1,q.x1)-max(box.x0,q.x0)>2 and min(box.y1,q.y1)-max(box.y0,q.y0)>4:
            print('overlap',repr(s),repr(o.get_text()))
    seen.append((o.get_text(),box))
stem='partB' if EN else 'partB_zh'
for suffix in ['pdf','png']:
    fig.savefig(OUT/f'{stem}.{suffix}',facecolor='white',dpi=400)
