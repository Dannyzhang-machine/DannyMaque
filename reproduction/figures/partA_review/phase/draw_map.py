"""Draw the descriptive map from check.py, with editable PDF and SVG text."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, font_manager
from scipy.ndimage import gaussian_filter, distance_transform_edt
from scipy.interpolate import RegularGridInterpolator

OUT=Path(__file__).resolve().parent
W,H=360,256
BRASS="#984c2d"
COBALT="#255989"
INK="#20333b"
QUIET="#52606a"
# Neutral is kept distinct from white, which denotes insufficient data.
PALETTE=colors.LinearSegmentedColormap.from_list('both',
    ["#f5c6a8","#fae0c9","#fdf4e9","#fcfcfb","#eef6fc","#d7eaf7","#b3d6ec"],N=512)
mpl.rcParams.update({
    'axes.linewidth':.65,'xtick.major.width':.6,'ytick.major.width':.6,
    'xtick.major.size':2.65,'ytick.major.size':2.65,'xtick.major.pad':3,'ytick.major.pad':3,
    'xtick.labelsize':6.8,'ytick.labelsize':6.8,'xtick.color':INK,'ytick.color':INK,
    'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'discard-map',
    'axes.unicode_minus':True,'mathtext.fontset':'stix','text.color':INK,
    'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':INK,
    'axes.labelcolor':INK,'axes.grid':False,'axes.labelsize':7.0,
    'lines.dash_capstyle':'butt', 'image.composite_image':False,
    'font.size':7.0, 'savefig.facecolor':'white', 'figure.facecolor':'white'
})
def u(p):
    return np.arcsinh(np.asarray(p)/140.)
def tick(v):
    return f'{v:,.0f}'.replace('-','−')
def draw(zh=False):
    def t(en,cn):return cn if zh else en
    fams=['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if zh else ['Arial','Liberation Sans','DejaVu Sans']
    fonts={f.name for f in font_manager.fontManager.ttflist}
    family=next((f for f in fams if f in fonts),None)
    if not family:
        if zh:return
        raise ValueError("Sans-serif font not found")
    mpl.rcParams['font.family']=family
    source=np.load(OUT/'surface.npz')
    a,b=source['a'],source['b']
    Z,L,R,N,neff,ipw,narrow,wide=source['fields']
    F=plt.figure(figsize=(W/72,H/72),dpi=180)
    def axes(x,y,w,h):return F.add_axes([x/W,y/H,w/W,h/H])
    ax=axes(39,32,303,184)
    txmax=8000
    tymin,tymax=-550,5200
    ax.set(xlim=u([0,txmax]),ylim=u([tymin,tymax]))
    def axis_ticks(func,labs):func(u(labs),[tick(lab) for lab in labs])
    axis_ticks(ax.set_xticks,[0,100,250,500,1000,2000,5000])
    axis_ticks(ax.set_yticks,[-500,-200,0,100,250,500,1000,2000,5000])
    ax.set_xlabel(t('Attacking value lost by folding (points)','退守放弃的进攻价值（点）'),labelpad=6)
    ax.set_ylabel(t('Estimated deal-in loss avoided by folding (points)','退守预计能避免的放铳损失（点）'),labelpad=6)
    # Smooth the silhouette only by removing cells, never by extending the support.
    raw=source['cut']<=0
    density=gaussian_filter(raw.astype(float),sigma=4.0,mode='nearest')
    mask=raw & (density>.82)
    lo,hi=-.065,.065
    norm=colors.Normalize(lo,hi,clip=True)
    # Only the shade field is a high-resolution image, contours and labels are vectors.
    ix=np.linspace(a[0],u(txmax),2525)
    iy=np.linspace(u(tymin),u(tymax),1534)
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
    ax.contour(a,b,np.where(mask,Z,np.nan),levels=[-.05,.05],colors=['#ebbea1','#9cc8df'],linewidths=.4,linestyles='solid',zorder=1)
    C=ax.contour(a,b,np.where(mask,Z,np.nan),levels=[-.04,-.02,.02,.04],
                 colors=['#d29269','#deac86','#94bdd8','#74aaca'],
                 linewidths=.6,linestyles='solid',zorder=1)
    ax.clabel(C,levels=[-.04,-.02,.02,.04],inline=True,fontsize=6.15,inline_spacing=2.9,
              fmt=lambda x:f"{x:+.2f}".replace("-","−"),colors=[BRASS,BRASS,COBALT,COBALT],
              manual=[(u(95),u(3000)),(u(327),u(1670)),(u(1900),u(600)),(u(3200),u(200))])
    ax.plot(u([0,5200]),u([0,5200]),lw=.8,ls=(0,(4.1,2.7)),color='#53626b',zorder=2)
    def label(x,y,s,c=INK,bold=False,fs=7,**kw):
        return ax.text(u(x),u(y),s,color=c,ha='center',va='center',weight='bold' if bold else 'regular',
                       fontsize=fs,zorder=5,**kw)
    label(110,1810,t('Folding favored','退守略优'),BRASS,True)
    label(1110,82,t('Pushing favored','进攻略优'),COBALT,True)
    label(4950,2460,t("Sparse data","样本稀疏"),QUIET,False,6.35)
    ang=np.degrees(np.arctan(184/(u(tymax)-u(tymin))*u(txmax)/303))
    annot=ax.annotate(t('Estimated saving = cost of folding','预计避险收益 = 退守代价'),
             (u(380),u(380)),xytext=(-2.6,6.4),textcoords='offset points',rotation=ang,
             va='center',ha='center',rotation_mode='anchor',color=QUIET,fontsize=6.55)
    cb=axes(132,234,117,4.2)
    bar=F.colorbar(mpl.cm.ScalarMappable(cmap=PALETTE,norm=norm),cax=cb,
                   orientation='horizontal',ticks=[-.06,0,.06])
    cb.tick_params(length=1.8,width=.45,labelsize=6.3,pad=2)
    cb.set_xticklabels(['−0.06','0','+0.06'])
    F.text(124/W,236/H,t("Better to fold","退守更好"),ha='right',va='center',fontsize=6.8,color=BRASS)
    F.text(257/W,236/H,t("Better to push","进攻更好"),ha='left',va='center',fontsize=6.8,color=COBALT)
    bar.outline.set_linewidth(.3)
    bar.outline.set_edgecolor('#65747e')
    cb.set_title(t('Estimated rank gain from pushing (places)','进攻相对退守的平均顺位改善（名）'),fontsize=6.8,pad=3.5)
    F.canvas.draw()
    renderer=F.canvas.get_renderer()
    for item in [ax.xaxis.label,ax.yaxis.label,cb.title,*ax.texts,*F.texts]:
        bb=item.get_window_extent(renderer)
        if bb.x0<0 or bb.y0<0 or bb.x1>F.bbox.width or bb.y1>F.bbox.height:
            raise ValueError('Text outside canvas: '+item.get_text())
    base=OUT/('map_zh' if zh else 'map')
    for ext,meta in [('png',{}),('svg',dict(Date=None)),('pdf',dict(CreationDate=None,ModDate=None))]:
        F.savefig(base.with_suffix('.'+ext),dpi=360,metadata=meta)
    plt.close(F)
if __name__=='__main__':
    draw()
    draw(zh=True)
