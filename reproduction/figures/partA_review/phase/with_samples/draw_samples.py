"""Draw the supplementary push-or-fold map using the saved fit and all 768 positions."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt
from scipy.interpolate import RegularGridInterpolator

OUT = Path(__file__).resolve().parent
PHASE = OUT.parent
sys.path.insert(0, str(PHASE))
from draw_map import W, H, mpl, plt, colors, font_manager, u, tick

# Ink from Fig. 3, warm and cool scales from Fig. 4.
INK, QUIET, FOLD, PUSH = "#1b2440", "#526477", "#ac5614", "#007969"
PALETTE=colors.LinearSegmentedColormap.from_list("gain",
    ["#ffac57","#ffd39d","#ffeed8","#fcfcfb","#ddf8ee","#9deace","#43d4ae"],N=512)
mpl.rcParams.update({"axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.linewidth": .55,
                     "xtick.major.width": .55, "ytick.major.width": .55,
                     "xtick.major.size": 2.1, "ytick.major.size": 2.1})

def sampled_positions():
    path = PHASE.parents[2] / 'data_summaries/20261204_rules_games/E6a_band_ipw/roots_768_scatter.json'
    raw = path.read_bytes()
    index = json.loads((PHASE / 'block_index.json').read_text(encoding='utf-8'))
    assert hashlib.sha256(raw).hexdigest() == index['sha256']
    rows = json.loads(raw)
    x, y = np.array([(r['delta_eff'], r['r_mid']) for r in rows], dtype=float).T
    assert len(x) == len(index['block']) == 768
    assert np.isfinite(x).all() and np.isfinite(y).all()
    return x, y

def draw(zh=False):
    def t(en,cn):return cn if zh else en
    fams=['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if zh else ['Arial','Liberation Sans','DejaVu Sans']
    fonts={f.name for f in font_manager.fontManager.ttflist}
    family=next((f for f in fams if f in fonts),None)
    if not family:
        if zh:return
        raise ValueError("Sans-serif font not found")
    mpl.rcParams['font.family']=family
    source=np.load(PHASE/'surface.npz')
    xobs,yobs=sampled_positions()
    a,b=source['a'],source['b']
    Z,L,R,N,neff,ipw,narrow,wide=source['fields']
    F=plt.figure(figsize=(W/72,H/72),dpi=180)
    def axes(x,y,w,h):return F.add_axes([x/W,y/H,w/W,h/H])
    ax=axes(45,32,299,184)
    # The small gap between the y-axis and x=0 reveals the 122 zero-cost cases.
    xlim=(a[0]-.078,a[-1]+.050)
    ylim=(b[0]-.030,b[-1]+.088)
    assert np.all((u(xobs)>xlim[0]) & (u(xobs)<xlim[1]))
    assert np.all((u(yobs)>ylim[0]) & (u(yobs)<ylim[1]))
    ax.set(xlim=xlim,ylim=ylim)
    def axis_ticks(func,labs):func(u(labs),[tick(lab) for lab in labs])
    axis_ticks(ax.set_xticks,[0,100,250,500,1000,2000,5000,10000])
    axis_ticks(ax.set_yticks,[-2000,-1000,-500,-200,0,100,250,500,1000,2000,5000])
    ax.set_xlabel(t('Attacking value lost by folding (points)','退守放弃的进攻价值（点）'),labelpad=6)
    ax.set_ylabel(t('Estimated deal-in loss avoided by folding (points)','退守预计能避免的放铳损失（点）'),labelpad=6)
    # Smooth the silhouette only by removing cells, never by extending the support.
    raw=source['cut']<=0
    density=gaussian_filter(raw.astype(float),sigma=4.0,mode='nearest')
    mask=raw & (density>.82)
    lo,hi=-.065,.065
    norm=colors.Normalize(lo,hi,clip=True)
    # Only the shade field is a high-resolution image, contours and labels are vectors.
    ix=np.linspace(a[0],a[-1],2525)
    iy=np.linspace(b[0],b[-1],1534)
    coords=np.stack(np.meshgrid(iy,ix,indexing='ij'),axis=-1)
    sm=RegularGridInterpolator((b,a),Z)(coords)
    support=RegularGridInterpolator((b,a),density)(coords)
    rgba=PALETTE(norm(sm),bytes=True)
    # Ease the outside silhouette to the paper. Excluded data cells stay completely blank.
    a1=np.clip((support-.66)/.335,0,1)
    edge=RegularGridInterpolator((b,a),distance_transform_edt(raw))(coords)
    a1=np.minimum(a1,np.clip((edge-1)/4,0,1))
    rgba[:,:,3]=np.where(np.isfinite(sm),np.rint(255*a1**2*(3-2*a1)),0).astype('uint8')
    ax.imshow(rgba,origin='lower',aspect='auto',extent=(ix[0],ix[-1],iy[0],iy[-1]),interpolation='none',rasterized=True,zorder=0)
    points=ax.scatter(u(xobs),u(yobs),s=1.10,color='#1b2440',alpha=.32,linewidths=0,
                      edgecolors='none',zorder=.65)
    points.set_gid('sampled-positions')
    ax.contour(a,b,np.where(mask,Z,np.nan),levels=[-.05,.05],colors=['#efac6c','#55c9ae'],linewidths=.4,linestyles='solid',zorder=1)
    C=ax.contour(a,b,np.where(mask,Z,np.nan),levels=[-.04,-.02,.02,.04],
                 colors=['#ed8a32','#f0a963','#53bea5','#16ad90'],
                 linewidths=.6,linestyles='solid',zorder=1)
    ax.clabel(C,levels=[-.04,-.02,.02,.04],inline=True,fontsize=6.15,inline_spacing=2.9,
              fmt=lambda x:f"{x:+.2f}".replace("-","−"),colors=[FOLD,FOLD,PUSH,PUSH],
              manual=[(u(95),u(3000)),(u(327),u(1670)),(u(1900),u(600)),(u(3200),u(200))])
    ax.plot(u([0,6400]),u([0,6400]),lw=.8,ls=(0,(4.1,2.7)),color='#526477',zorder=2)
    def label(x,y,s,c=INK,bold=False,fs=7,**kw):
        return ax.text(u(x),u(y),s,color=c,ha='center',va='center',weight='bold' if bold else 'regular',
                       fontsize=fs,zorder=5,**kw)
    label(110,1810,t('Folding favored','退守略优'),FOLD,True)
    label(1250,113,t('Pushing favored','进攻略优'),PUSH,True)
    # A single legend key in the clear lower right margin, outside the sample cloud.
    ax.scatter([.748],[.039],s=3.7,color='#526477',linewidths=0,transform=ax.transAxes,zorder=4)
    ax.text(.765,.039,t('Sampled positions (768)','抽样局面（768 个）'),fontsize=6.2,
            ha='left',va='center',color=QUIET,transform=ax.transAxes,zorder=5)
    ang=np.degrees(np.arctan(184/(ylim[1]-ylim[0])*(xlim[1]-xlim[0])/299))
    annot=ax.annotate(t('Estimated saving = cost of folding','预计避险收益 = 退守代价'),
             (u(665),u(665)),xytext=(-2.6,6.4),textcoords='offset points',rotation=ang,
             va='center',ha='center',rotation_mode='anchor',color=QUIET,fontsize=6.55)
    cb=axes(132,234,117,4.2)
    bar=F.colorbar(mpl.cm.ScalarMappable(cmap=PALETTE,norm=norm),cax=cb,
                   orientation='horizontal',ticks=[-.06,0,.06])
    cb.tick_params(length=1.8,width=.45,labelsize=6.3,pad=2)
    cb.set_xticklabels(['−0.06','0','+0.06'])
    F.text(124/W,236/H,t("Better to fold","退守更好"),ha='right',va='center',fontsize=6.8,color=FOLD)
    F.text(257/W,236/H,t("Better to push","进攻更好"),ha='left',va='center',fontsize=6.8,color=PUSH)
    bar.outline.set_linewidth(.3)
    bar.outline.set_edgecolor('#8495ab')
    cb.set_title(t('Smoothed gain from pushing (places)','进攻相对退守的顺位改善（平滑估计，名）'),fontsize=6.8,pad=3.5)
    F.canvas.draw()
    renderer=F.canvas.get_renderer()
    for item in [ax.xaxis.label,ax.yaxis.label,cb.title,*ax.texts,*F.texts]:
        bb=item.get_window_extent(renderer)
        if bb.x0<0 or bb.y0<0 or bb.x1>F.bbox.width or bb.y1>F.bbox.height:
            raise ValueError('Text outside canvas: '+item.get_text())
    base=OUT/('map_samples_zh' if zh else 'map_samples')
    for ext,meta in [('png',{}),('svg',dict(Date=None)),('pdf',dict(CreationDate=None,ModDate=None))]:
        F.savefig(base.with_suffix('.'+ext),dpi=360,metadata=meta)
    plt.close(F)
if __name__=='__main__':
    draw()
    if '--zh' in sys.argv: draw(zh=True)
