"""Figure 6. The 15 projected hulls are combined by earliest attainment, interpolated between tested rates.
Thumbnails show individual hulls at 0, 20, 50, 70 and 100 percent.
Row b keeps the same azimuth as a but uses zero elevation for an exact vertical place scale.
Run python draw.py for Chinese or python draw.py en for English.
"""
from pathlib import Path
import sys, json, os
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import patheffects as pe
from itertools import permutations
from scipy.spatial import ConvexHull
from PIL import Image

OUT=Path(__file__).resolve().parent
HERE=OUT
EN='en' in sys.argv[1:]
t=lambda zh,en:en if EN else zh
SRC,ZOOM=(HERE/os.environ.get(k.upper(),k) for k in ('glow','zoom'))
C=json.loads((SRC/'camera.json').read_text(encoding='utf8'))
Z=json.loads((ZOOM/'camera.json').read_text(encoding='utf8'))
assert C["az"]==Z["az"]
# Exact CPU geometry and color transforms of render_boxes.py and render_glow.py.
rgb = lambda h: np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
B4 = np.array([[1, -.5, -.5], [0, 3**.5 / 2, -3**.5 / 2]]) * (2 / 3)**.5; UP = (4 / 3)**.5
def xyz(V): V = np.atleast_2d(np.asarray(V, float))[:, :4]; return np.c_[(V[:, 1:] - 2.5) @ B4.T, -(V[:, 0] - 2.5) * UP]
def view(c=C):                                                             # 行：右、上、朝向读者
    a, e = np.radians(c['az']), np.radians(c['el']); return np.array([[-np.sin(a), np.cos(a), 0], [-np.sin(e) * np.cos(a), -np.sin(e) * np.sin(a), np.cos(e)], [np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]])
FRAME = xyz(list(permutations([1., 2, 3, 4])))
def planes(X):
    h = ConvexHull(X); t = X[h.simplices]; ar = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1); e, i = np.unique(h.equations.round(6), axis=0, return_inverse=True); return e, np.bincount(i.ravel(), ar)

RAMPS = dict(
    passive='#f0c748,#b5dc4b,#55d279,#14bba0,#169dc8,#3d65b8',
    seen='#ffba34,#ff8a36,#fb5b45,#e94176,#bb3fa9,#733dac',
    hidden='#4ddba0,#20caca,#1eb1f0,#417df2,#6254de,#8b43bd')
M1 = np.array([[.4122214708, .5363325363, .0514459929], [.2119034982, .6806995451, .1073969566], [.0883024619, .2817188376, .6299787005]]); M2 = np.array([[.2104542553, .7936177850, -.0040720468], [1.9779984951, -2.4285922050, .4505937099], [.0259040371, .7827717662, -.8086757660]])
def ramp(c, x):
    from scipy.interpolate import PchipInterpolator; k = np.array([rgb(h) for h in c['ramp'].split(',')]); k = np.where(k <= .04045, k / 12.92, ((k + .055) / 1.055) ** 2.4); k = np.cbrt(k @ M1.T) @ M2.T; y = PchipInterpolator(np.linspace(0, 1, len(k)), k)(np.asarray(x, float)); y = ((y @ np.linalg.inv(M2).T) ** 3 @ np.linalg.inv(M1).T).clip(0, 1); return np.where(y <= .0031308, y * 12.92, 1.055 * y ** (1 / 2.4) - .055)
TEXT, GREY, EDGE, BACK, DOT = '#1b2440', '#556882', '#8495ab', '#c5cfdf', '#e0186c'
KIND=[('passive','意外助攻','Accidental help'),('seen','主动推人，进度可见','Targeted push, progress visible'),('hidden','主动推人，进度隐藏','Targeted push, progress hidden')]
mpl.rcParams.update({'font.family': 'Arial' if EN else 'Microsoft YaHei', 'font.size': 7.2, 'text.color': TEXT, 'axes.labelcolor': TEXT, 'axes.edgecolor': TEXT, 'xtick.color': TEXT, 'ytick.color': TEXT, 'axes.linewidth': .52, 'xtick.major.width': .52, 'ytick.major.width': .52, 'xtick.major.size': 2.1, 'ytick.major.size': 2.1, 'pdf.fonttype': 42, 'axes.unicode_minus': False})
R0=view(dict(C,el=0)); R = view(C); S = C['half']; pr = lambda V: (xyz(V) @ R.T)[:, :2]
def frame(a, front):
    E = {}; e, _ = planes(FRAME); Q = FRAME @ R.T
    for p in e:
        i = np.flatnonzero(abs(FRAME @ p[:3] + p[3]) < 1e-4); c = FRAME[i].mean(0); u = FRAME[i[0]] - c; u /= np.linalg.norm(u); v = np.cross(p[:3], u); o = i[np.argsort(np.arctan2((FRAME[i] - c) @ v, (FRAME[i] - c) @ u))]
        for x, y in zip(o, np.roll(o, -1)): E.setdefault((min(x, y), max(x, y)), []).append(p[:3] @ R[2])
    for (x, y), v in E.items():
        f = max(v) > 1e-6
        if f == front: a.plot(*Q[[x, y], :2].T, color='#8c9db6' if f else BACK, lw=.73 if f else .52, alpha=1., ls='-' if f else (0, (4, 3)), zorder=6 if f else 1, solid_capstyle='round')
from scipy.ndimage import gaussian_filter
from PIL import ImageDraw

LEVELS=[0,.1,.2,.3,.4,.45,.5,.55,.6,.65,.7,.75,.8,.9,1]
def load_hulls(kind):
    return {r:xyz(np.load(HERE/'boxes'/f'{kind}_{r:g}.npz')['body']) for r in LEVELS}
def shade(X,extent,step,colour,camera):
    # Camera-space face normals on the visible side of the sampled convex hull.
    P=X@camera.T
    outline=P[ConvexHull(P[:,:2]).vertices,:2]
    lo=np.maximum(outline.min(0)-.03, np.array(extent[::2])-.03)
    hi=np.minimum(outline.max(0)+.03, np.array(extent[1::2])+.03)
    w,h=np.ceil((hi-lo)/step).astype(int)
    hull=ConvexHull(P)
    L=np.array([-.62,.71,.38])
    lum=Image.new('F',(w,h),0)
    pen=ImageDraw.Draw(lum)
    for f,n in zip(hull.simplices,hull.equations):
        if n[2]<=0: continue
        coords=np.round((P[f,:2]-lo)/step).astype(int)
        pen.polygon(list(map(tuple,coords)),fill=float(n[:3]@L+1.1))
    raw=np.asarray(lum)
    blur=lambda a:gaussian_filter(a,.05/step)
    norm=blur((raw>0).astype(float))
    val=blur(raw)/np.maximum(norm,1.e-6)-1.1
    tone=np.clip(.92+.27*val,.69,1.18)
    col=(tone[...,None]*colour[None,None,:]).clip(0,1)
    col+=.13*(1-col)
    return outline, col, [lo[0],lo[0]+w*step,lo[1],lo[1]+h*step]
def stages(x0,bodies,ck,kind):
    # Same view and magnification across all columns. The order follows probability.
    ticks=[0,.2,.5,.7,1]
    yy=YZ+ZH+16.7
    le=x0+7.5
    length=CW-19
    key=F.add_axes([le/W,(yy-2.1)/Hh,length/W,2.30/Hh])
    key.imshow(ramp(ck,np.linspace(0,1,511))[None],extent=(0,1,0,1),aspect='auto')
    key.axis('off')
    for s in ticks:
        xx=le+length*s
        marker(xx,yy-.95,'o',ms=3.3,mfc=ramp(ck,s),mec='white',mew=.5,zorder=6)
        txt(xx,yy-7.55,f'{s:.0%}',6.4,ha='center',color=TEXT)
        box=[-1.65,1.65,-2.,.22]
        scale=6.88
        a=F.add_axes([(xx+box[0]*scale)/W,(yy+1.4-(5.15 if kind=="passive" else 0))/Hh,3.3*scale/W,2.22*scale/Hh])
        v,col,ext=shade(bodies[s],box,1/(12*scale),ramp(ck,s),R)
        clip=mpl.patches.Polygon(v,closed=True,facecolor='none',edgecolor='none')
        a.add_patch(clip)
        pic=a.imshow(col,origin='lower',extent=ext,interpolation='bilinear',zorder=2)
        pic.set_clip_path(clip)
        a.plot(*np.vstack([v,v[0]]).T,color=.66*ramp(ck,s)+.34*rgb(TEXT),lw=.39,zorder=3)
        a.set(xlim=box[:2],ylim=box[2:])
        a.axis('off')

def draw_volume(ax,all_bodies,box,width,zoom):
    from scipy.ndimage import distance_transform_edt as edt
    camera=R0 if zoom else R
    step=(box[1]-box[0])/(width/72*480)
    ww=round(width/72*480)
    hh=round((box[3]-box[2])/step)
    prob=np.full((hh,ww),1.)
    for i,r0 in enumerate(LEVELS):
        P=all_bodies[r0]@camera.T
        v=P[ConvexHull(P[:,:2]).vertices,:2]
        mask=Image.new('L',(ww,hh),0)
        ImageDraw.Draw(mask).polygon(list(map(tuple,np.round((v-np.array(box[::2]))/step).astype(int))),fill=1)
        inside=np.asarray(mask).astype(bool)
        sd=edt(~inside)-edt(inside)
        if i==0:
            prev=sd
            prob[inside]=0
        else:
            band=(prev>0)&inside
            frac=prev[band]/(prev[band]-sd[band])
            prob[band]=last+(r0-last)*frac
            prev=np.minimum(prev,sd)
        last=r0
    lut=ramp(CK,np.linspace(0,1,1025))
    field=gaussian_filter(prob,.011/step)
    rgba=lut[(1024*field).round().astype(int)]
    rgba=.118+.882*rgba
    _,light,ext=shade(np.vstack(list(all_bodies.values())),box,step,np.full(3,.72),camera)
    y,x=np.indices((hh,ww))
    ix=np.clip(np.round(x+(box[0]-ext[0])/step).astype(int),0,light.shape[1]-1)
    iy=np.clip(np.round(y+(box[2]-ext[2])/step).astype(int),0,light.shape[0]-1)
    tone=light[iy,ix,0]/.754
    edge=-prev*step
    tone=1+(.18 if zoom else .75)*(tone-1)-.126*np.exp(-edge.clip(min=0)/.041)
    rgba=np.dstack([(rgba*tone[:,:,None]).clip(0,1),gaussian_filter((edge>0)*1.,.52)])
    if not zoom:
        # Ground shadow on the lower face of the frame
        X=np.vstack(list(all_bodies.values())).copy()
        X[:,2]=FRAME[:,2].min()
        uv=(X@R.T)[:,:2]
        uv=uv[ConvexHull(uv).vertices]
        shadow=Image.new('F',(ww,hh),0)
        ImageDraw.Draw(shadow).polygon(list(map(tuple,((uv+S)/step).astype(int))),fill=1.)
        foot=FRAME[FRAME[:,2]==FRAME[:,2].min()]@R.T
        foot=foot[ConvexHull(foot[:,:2]).vertices,:2]
        floor=mpl.patches.Polygon(foot,closed=True,facecolor='none',edgecolor='none')
        ax.add_patch(floor)
        sh=ax.imshow(np.tile(rgb('#8392ba'),(hh,ww,1)),origin='lower',extent=box,alpha=.18*gaussian_filter(np.asarray(shadow),.13/step),zorder=1.4)
        sh.set_clip_path(floor)
    ax.imshow(rgba,origin='lower',extent=box,interpolation='bilinear',zorder=2.)

def sweep(kind):
    f = sorted((float(p.stem.split('_')[1]), p) for p in (HERE / 'boxes').glob(f'{kind}_*.npz')); q = [np.load(p) for _, p in f]; return np.array([p for p, _ in f]), np.stack([z['dot_all'][:, 0] - z['best_all'] for z in q]), np.stack([z['dot'] for z in q]), np.stack([z['tri'] for z in q])

W,Hh=448,364
LEFT,GAP,BOXH=33,14,122
CW=(W-LEFT-9-2*GAP)/3
ZH=CW*Z['aspect']
YZ,YC,HC=119,31,65
F=plt.figure(figsize=(W/72,Hh/72),dpi=600)
rng=np.random.default_rng(0)
def txt(x,y,s,sz=7.0,**kw):
    return F.text(x/W,y/Hh,s,fontsize=sz,va='center',**kw)
def line(x,y,x1,y1,**kw):
    F.add_artist(Line2D([x/W,x1/W],[y/Hh,y1/Hh],**kw))
def marker(x,y,m,**kw):
    F.add_artist(Line2D([x/W],[y/Hh],ls='',marker=m,**kw))

for k,(kind,zh,en) in enumerate(KIND):
    x0=LEFT+k*(CW+GAP)
    r,g,D,A=sweep(kind)
    assert g.shape==(15,125) and np.array_equal(r,LEVELS)
    assert np.all(g >= -1e-5)
    CK=dict(C,ramp=RAMPS[kind])
    col=ramp(CK,r)
    m=g.mean(1)
    print(kind, 'mean costs', np.round(m,4))
    txt(x0+CW/2,Hh-8,t(zh,en),7.5,ha='center')
    bx, by = x0 + CW / 2 - BOXH / 2, Hh - 15 - BOXH; a = F.add_axes([bx / W, by / Hh, BOXH / W, BOXH / Hh]); a.set(xlim=(-S, S), ylim=(-S, S)); a.set_aspect('equal'); a.axis('off'); frame(a, False); bodies=load_hulls(kind); stages(x0,bodies,CK,kind); draw_volume(a,bodies,[-S,S,-S,S],BOXH,False); frame(a, True)
    e = [Z['cx'] - Z['half'], Z['cx'] + Z['half'], Z['cy'] - Z['half'] * Z['aspect'], Z['cy'] + Z['half'] * Z['aspect']]
    b = F.add_axes([x0 / W, YZ / Hh, CW / W, ZH / Hh]); draw_volume(b,bodies,e,CW,True); b.set(xlim=e[:2], ylim=e[2:], xticks=[], yticks=[]); [s.set(color='#607388', linewidth=.50) for s in b.spines.values()]
    q,p=(xyz(A)@R0.T)[:,:2].mean(0),(xyz(D)@R0.T)[:,:2]
    # Changes of the reference optimum across probabilities are sub-pixel at print size.
    assert np.max(np.linalg.norm((xyz(A)@R0.T)[:,:2]-q,axis=1))*CW/(2*Z['half'])<.1
    b.plot(*q,'^',ms=9.8,mfc='white',mec=TEXT,mew=.78,zorder=6,
           path_effects=[pe.withStroke(linewidth=1.7,foreground='white')])
    b.plot(*p.T,color='white',lw=2.15,zorder=6.5,solid_capstyle='round',solid_joinstyle='round')
    b.plot(*p.T,color=TEXT,lw=.78,zorder=7,solid_joinstyle='round')
    for i in range(len(r)):
        b.plot(*p[i],'o',ms=3.75,mfc=col[i],mec='white',mew=.54,zorder=8+i/100)
    if k==0:
        height=.2*UP
        u,v=e[0]+.075*(e[1]-e[0]),e[3]-.095*(e[3]-e[2])
        b.plot([u,u],[v-height,v],color=TEXT,lw=.77,zorder=9,solid_capstyle='butt')
        b.text(u+.036,v-height/2,t('0.2 名','0.2 places'),va='center',fontsize=6.4,zorder=9)

    c=F.add_axes([x0/W,YC/Hh,CW/W,HC/Hh])
    xx=np.linspace(0,1,500)
    im=c.imshow((.65+.35*ramp(CK,xx))[None],extent=(0,1,0,1),aspect='auto',zorder=1)
    im.set_clip_path(mpl.patches.Polygon(np.r_[[[0,0]],np.c_[xx,np.interp(xx,r,m)],[[1,0]]],transform=c.transData))
    jitter=rng.uniform(-.017,.017,g.shape)
    c.set(xlim=(-.027,1.027),ylim=(-.025,.56))
    c.spines[['top','right','bottom']].set_visible(False)
    c.spines['left'].set_color(EDGE)
    c.spines['left'].set_bounds(0,.55)
    c.axhline(0,c=EDGE,lw=.46,zorder=.3)
    for y in [.2,.4]:
        c.axhline(y,c=BACK,alpha=.45,lw=.38,ls=(0,(2.5,3)),zorder=.25)
    c.scatter((r[:,None]+jitter).ravel(),g.ravel(),s=1.46,
              color=np.repeat(col,g.shape[1],0),alpha=.55,lw=0,zorder=2,clip_on=False)
    c.plot(r,m,color=TEXT,lw=.98,zorder=3,clip_on=False)
    c.scatter(r,m,s=10.7,c=col,ec='white',lw=.50,zorder=4,clip_on=False)
    if k==0:
        # A line sample, separate from the plotted observations.
        c.plot([.067,.146],[.82,.82],lw=.94,color=TEXT,transform=c.transAxes)
        c.scatter(.106,.82,s=11,c=[col[9]],ec='white',lw=.50,zorder=4,transform=c.transAxes)
        c.text(.175,.82,t('125 桌均值','Mean over 125 tables'),ha='left',va='center',transform=c.transAxes,fontsize=6.6,color=GREY)
    c.set_xticks([0,.5,.7,1],['0','50%','70%','100%'])
    c.set_yticks([0,.2,.4],['0','0.2','0.4'] if k==0 else [])
    c.tick_params(labelsize=6.4,color=EDGE,pad=2.4)
    # A small label at the last mean. The physical y-scale is shared across rules.
    top_y=[.125,.495,.153][k]
    c.annotate(f'{m[-1]:.3f}',xy=(1,m[-1]),xycoords='data',xytext=(.80 if k!=1 else .76,top_y),textcoords='data',
               ha='center',va='center',color=TEXT,fontsize=6.55,
               arrowprops=dict(arrowstyle='-',color=GREY,lw=.44,shrinkA=1.8,shrinkB=2.7),
               path_effects=[pe.withStroke(linewidth=1.2,foreground='white')],zorder=6)
for y,letter in ((Hh-8,'a'),(YZ+ZH-3,'b'),(YC+HC,'c')):
    txt(4,y,letter,9.5,weight='bold')
# The middle row compares two policies on the same reference table.
ty=108.4
marker(131,ty,'^',ms=5.55,mfc='white',mec=TEXT,mew=.72)
txt(137,ty,t('针对这桌优化的策略','Optimized for this table'),6.7)
marker(242,ty,'o',ms=4.05,mfc='white',mec=TEXT,mew=.74)
txt(248,ty,t('所有牌桌共用的策略','One policy for all tables'),6.7)
txt(6,YC+HC/2-2,t('名次损失','Cost (places)'),7.0,rotation=90,ha='center')
for k in range(3):
    txt(LEFT+k*(CW+GAP)+CW/2,8.1,t("失手后助攻的概率","Chance of help after a risky move fails") if k==0
        else t("推人成功的概率","Chance of a successful push"),6.7,ha='center')
F.canvas.draw()
rend=F.canvas.get_renderer()
seen=[]
for obj in F.findobj(mpl.text.Text):
    if not (obj.get_visible() and obj.get_text().strip()):continue
    box=obj.get_window_extent(rend)
    if box.x0<-.5 or box.x1>F.bbox.width+.5 or box.y0<-.5 or box.y1>F.bbox.height+.5:
        print('outside',obj.get_text())
    for text,test in seen:
        if min(box.x1,test.x1)-max(box.x0,test.x0)>1 and min(box.y1,test.y1)-max(box.y0,test.y0)>1:
            print('overlap',text,obj.get_text())
    seen.append((obj.get_text(),box))
stem='partE' if EN else 'partE_zh'
for ext in ['png','pdf']:
    F.savefig(OUT/f'{stem}.{ext}',facecolor='white')
