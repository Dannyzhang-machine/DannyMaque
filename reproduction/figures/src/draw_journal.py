"""Vector figures for the single-column manuscript. All data panels read
measurements.json. Run prepare_journal.py --refresh to rebuild it from the
experiment archive. The tile example and the branching sketch are schematic.
"""
import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, Polygon
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib import font_manager as fm
import numpy as np
from prepare_journal import SNAPSHOT, co_seated, fit, matched, read, setting_effects

PAPER = Path(__file__).resolve().parents[2]
OUT = SNAPSHOT.parent
INK, MID, LIGHT = "#203742", "#536873", "#A5B6BA"
TEAL, SEA, MIST = "#24796F", "#79B7AA", "#EAF5F1"
BLUE, AZURE, ICE = "#315F87", "#88ADCA", "#EBF2F9"
RUST, ROSE, BLUSH = "#AC5445", "#DB9181", "#FBEFEB"
GOLD, SAND, CREAM = "#9A651F", "#D6AE65", "#FAF4E7"
RULE, PAPER_BG = "#DCE5E6", "#F4F7F7"
PAL = [TEAL, GOLD, RUST]
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "axes.unicode_minus": True, "mathtext.fontset": "stix", "pdf.fonttype": 42,
    "font.size": 8.0, "axes.labelsize": 8.0, "text.color": INK, "axes.edgecolor": LIGHT,
    "axes.labelcolor": MID, "axes.linewidth": .55, "xtick.color": MID, "ytick.color": MID,
    "xtick.labelsize": 7.25, "ytick.labelsize": 7.25, "lines.solid_capstyle":"round",
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 3, "ytick.major.pad": 3,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left":False,
    "legend.frameon":False, "legend.fontsize":7.25, "legend.handletextpad":.4,
    "legend.columnspacing":1.1, "legend.handlelength":1.45, "savefig.facecolor": "white"
})
W = 448


def canvas(h):
    f = plt.figure(figsize=(W/72, h/72), dpi=140)
    f.h = h
    return f


def area(f, x, y, w, h, grid="y"):
    ax = f.add_axes([x/W, y/f.h, w/W, h/f.h])
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, lw=.45, color=RULE)
    return ax


def txt(f, x, y, t, fs=8, col=INK, bold=False, ha="left", **kw):
    return f.text(x/W, y/f.h, t, fontsize=fs, ha=ha, va="center", color=col,
                  fontweight="bold" if bold else "normal", **kw)


def heading(f, x, y, tag, title):
    txt(f,x,y,tag,8.4,TEAL,True)
    txt(f,x+12,y,title,8.8,INK,True)


def hair(f, x1, y1, x2, y2, col=RULE, lw=.6):
    f.add_artist(Line2D([x1/W, x2/W],[y1/f.h,y2/f.h], transform=f.transFigure,
                        color=col, lw=lw))


def save(f, name):
    out = OUT / (name + ".pdf")
    f.savefig(out, metadata={"CreationDate":None, "ModDate":None,
                            "Creator":"Matplotlib", "Title":name.capitalize()})
    plt.close(f)
    print(out.name)


def card(ax, x, y, w, h, fill, edge="none", rad=3, z=1, lw=.6):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={rad}",
                 edgecolor=edge,facecolor=fill, lw=lw,zorder=z))


def art(f):
    a = area(f,0,0,W,f.h,None)
    a.set(xlim=(0,W),ylim=(0,f.h))
    a.axis("off")
    return a


def tile(ax,x,y,v,s,w=24,h=33,edge="#ADBDBB",face="#FFFEFA"):
    # Numbers above the suit marks also allow reading at a reduced scale.
    card(ax,x,y-1.5,w,h,"#C1D4D0",rad=2.3)
    card(ax,x,y,w,h,face,edge,rad=2.3,z=2,lw=.55)
    c = dict(m=RUST,p=BLUE,s=TEAL,e=INK)[s]
    ax.text(x+w/2,y+(.54 if s=="e" else .76)*h,str(v),color=c,
            va="center",ha="center",fontsize=w*(.58 if s=="e" else .49),
            weight="bold", zorder=5)
    if s=="e":
        return
    if s=="m":
        # Glyph falls back to the conventional suit symbol on non-CJK systems.
        cn=Path("C:/Windows/Fonts/simkai.ttf")
        fp=fm.FontProperties(fname=cn) if cn.exists() else None
        ax.text(x+w/2,y+.30*h,"萬" if fp else "m",ha="center",va="center",
                fontsize=w*.50,fontproperties=fp,color=RUST,zorder=5)
        return
    coords={3:[(-1,1),(0,0),(1,-1)],4:[(-1,1),(-1,-1),(1,1),(1,-1)],
            5:[(-1,1),(-1,-1),(1,1),(1,-1),(0,0)],
            6:[(a,b) for a in (-1,1) for b in (-1,0,1)],
            7:[(0,1)]+[(a,b) for b in (0,-1) for a in (-1,0,1)],
            8:[(a,b) for a in (-1.3,-.44,.44,1.3) for b in (-.75,.75)],
            9:[(a,b) for b in (1,0,-1) for a in (-1,0,1)]}
    for i,j in coords[v]:
        xx=x+w*(.5+i*.20)
        yy=y+h*(.295+j*.13)
        if s=="s":
            ax.plot([xx,xx],[yy-.044*h,yy+.044*h],lw=.065*w,color=c,zorder=4)
        else:
            ax.add_patch(Circle((xx,yy),.063*w,lw=.75,fill=False,edgecolor=c,zorder=4))


def choice(data):
    f=canvas(181)
    a=art(f)
    card(a,1,132,446,48,PAPER_BG,rad=4)
    txt(f,9,166,"East 3",10,INK,True)
    txt(f,9,150,"22 draws left",7.8,MID)
    for x,seat,score,detail,c in [
        (88,"East","28,400","Dealer",MID), (165,"South","24,100","Your seat",TEAL),
        (247,"West","21,000","Open triplet of sevens",BLUE),
        (355,"North","25,500","Riichi · East discarded",RUST)]:
        hair(f,x-8,140,x-8,172,"#CFDCDD")
        txt(f,x,170,seat,7.6,c,True)
        txt(f,x,157,score,10.8,INK,True)
        txt(f,x,144,detail,7.55,c)
    groups=[(12,"Characters","m",[1,2,3]),(101,"Dots","p",[4,5,6]),
            (190,"Bamboo","s",[4,5,6,7,8]),(333,"Pair","e",["E","E"]),
            (406,"Draw","m",[5])]
    for base,head,suit,vals in groups:
        xx=base+(len(vals)*26-2)/2
        txt(f,xx,119,head,7.6,TEAL if head=="Draw" else MID,True,ha="center")
        for i,v in enumerate(vals):
            tile(a,base+26*i,79,v,suit,edge=TEAL if head=="Draw" else "#A7B9B7",
                 face=MIST if head=="Draw" else "#FFFEFA")
    card(a,1,2,242,63,MIST,rad=4)
    card(a,248,2,199,63,BLUSH,rad=4)
    txt(f,10,51,"Push",9.3,TEAL,True)
    txt(f,41,51,"Discard the five of characters",8.35,INK,True)
    txt(f,10,33,"Win with any of these",8.25)
    txt(f,10,20,"three bamboo tiles.",8.25)
    for k,v in enumerate([3,6,9]):
        tile(a,150+k*25,12,v,"s",w=20,h=28,edge="#99BFB6")
    txt(f,258,51,"Fold",9.3,RUST,True)
    txt(f,286,51,"Discard an East wind",8.35,INK,True)
    txt(f,258,33,"Avoid a loss to North, but give up",8.25)
    txt(f,258,20,"the chance to win on the next draw.",8.25)
    save(f,"choice")


def threshold(data):
    f=canvas(155)
    heading(f,3,146,"a","Can the choice reverse?")
    heading(f,172,146,"b","Decisions")
    heading(f,299,146,"c","Rank gain from pushing")
    txt(f,3,131,"Cost of folding minus saving",7.5,MID)
    txt(f,172,131,"Share",7.5,MID)
    txt(f,229,131,"Changed",7.5,MID)
    txt(f,299,131,"Same pair of discards",7.5,MID)
    a=area(f,66,29,90,91,None)
    a.set(xlim=(-1,1),ylim=(-.5,2.5),yticks=[],xticks=[])
    a.spines["bottom"].set_visible(False)
    a.axvline(0,ls=(0,(2.6,2.6)),lw=.9,color=MID)
    txt(f,66,19,"Fold",7.4,RUST,True)
    txt(f,111,19,"0",7.4,MID,ha="center")
    txt(f,156,19,"Push",7.4,TEAL,True,ha="right")
    b=area(f,299,29,144,91,"x")
    b.set(xlim=(-.159,.092),ylim=(-.5,2.5),yticks=[],xticks=[-.15,-.1,-.05,0,.05])
    b.set_xticklabels(["−0.15","−0.10","−0.05","0","+0.05"])
    b.axvline(0,color=MID,lw=.8,ls=(0,(2.5,2.5)))
    b.spines["bottom"].set_visible(False)
    for x in (163,290):
        hair(f,x,14,x,137)
    for y,key,label,col,segment in zip((2,1,0),("below","inside","above"),
                                      ("Push","Critical band","Fold"),PAL,
                                      ((.21,.87),(-.37,.41),(-.80,-.20))):
        row=data["threshold"][key]
        yy=29+(y+.5)*91/3.
        txt(f,3,yy,label,8.5,col,True)
        a.plot(segment,[y,y],color=col,lw=1.65,marker="o",markersize=4,
               markerfacecolor="white",markeredgewidth=1.1)
        txt(f,172,yy+3,f"{row['share']:.1%}",8.4,INK,True)
        txt(f,229,yy+3,f"{row['change']:.1%}",8.4,INK,True)
        for xx,k in [(172,"share"),(229,"change")]:
            hair(f,xx,yy-6,xx+45,yy-6,RULE,2.7)
            hair(f,xx,yy-6,xx+45*row[k],yy-6,col,2.7)
        m,l,r=row["push_gain"]
        b.plot([l,r],[y-.09]*2,c=col,lw=1.4)
        b.scatter([m],[y-.09],c=col,s=27,edgecolors="white",linewidths=.7,zorder=4)
        b.text(m,y+.19,f"{m:+.3f}".replace("-","−"),color=col,fontsize=7.7,ha="center",
               va="center",weight="bold")
    txt(f,3,5,"Five predictors, schematic range",7.15,MID)
    txt(f,172,5,"Changes over all discards",7.15,MID)
    txt(f,299,5,"Favors folding",7.15,RUST)
    txt(f,444,5,"Favors pushing",7.15,TEAL,ha="right")
    save(f,"threshold")


def training(data):
    f=canvas(206)
    t=data["training"]
    heading(f,3,196,"a","Trajectory training")
    heading(f,224,196,"b","Paired gains on new walls")
    txt(f,3,182,"Mean rank against M-DQN   ·   lower is better",7.6,MID)
    txt(f,224,182,"Rank gain over the indicated reference",7.6,MID)
    ax=area(f,26,101,181,70)
    xx=np.array([int(x) for x in t["monitoring_rank_and_ci95_half_width"]])
    y,e=np.array(list(t["monitoring_rank_and_ci95_half_width"].values())).T
    ax.set(xlim=(0,1050),ylim=(2.55,2.41),yticks=np.arange(2.42,2.55,.04),
           xticks=[50,250,500,750,1000])
    ax.set_xlabel("Training iteration",labelpad=3)
    ax.axhline(t["monitoring_pi0_mean_rank"],lw=.8,ls=(0,(4,2)),color=MID)
    ax.axvspan(475,725,color=PAPER_BG,zorder=0)
    for mask in (xx<500,xx>700):
        ax.errorbar(xx[mask],y[mask],e[mask],fmt="o-",ms=3.8,lw=1.15,elinewidth=.8,
                    color=BLUE,mec="white",mew=.45,ecolor=AZURE,capsize=1.5)
    ax.text(601,2.525,"Imitation",ha="center",va="top",fontsize=7,color=MID)
    ax.text(600,2.445,"Missing\nrecords",ha="center",va="center",fontsize=6.8,color=MID)
    b=area(f,317,101,125,70,"x")
    b.spines["bottom"].set_visible(False)
    b.set(xlim=(-.016,.043),ylim=(-.5,4.5),xticks=[-.01,0,.01,.02,.03,.04],yticks=[])
    b.set_xticklabels(["−.01","0",".01",".02",".03",".04"])
    b.axvline(0,color=MID,lw=.7)
    b.set_xlabel("Positive favors later policy",labelpad=3)
    for k,(p,l) in enumerate([("pi0 - rl_v1","Original     0 → 482"),
                              ("pi0 - v2_it250","Retuned    0 → 250"),
                              ("pi0 - v2_it500","Retuned    0 → 500"),
                              ("pi0 - v2_it750","Retuned    0 → 750"),
                              ("v2_it250 - v2_it750","Retuned  250 → 750")]):
        m,e=t["paired_gain_and_ci95_half_width"][p]
        c=BLUE if k==0 else (RUST if k==4 else TEAL)
        txt(f,224,164-14*k,l,7.65,c,k in (0,4))
        b.plot([m-e,m+e],[4-k]*2,lw=1.45,color=c,alpha=.8)
        b.scatter(m,4-k,s=22,c=c,marker="D" if k==4 else "o",zorder=4,lw=.5,edgecolors="white")
    hair(f,2,68,446,68)
    heading(f,3,57,"c","One position, several possible first moves")
    ax2=art(f)
    for i,(y,c) in enumerate([(38,BLUE),(23,TEAL),(8,GOLD)]):
        ax2.plot([66,84,96],[23,y,y],lw=.9,color=c)
        ax2.plot([121,208],[y,y],lw=.65,color=LIGHT,zorder=0)
        ax2.scatter([66],[23],s=15,color=INK,zorder=5)
        txt(f,101,y,"abc"[i],9,c,True)
        for j in range(8):
            card(ax2,122+j*10.4,y-4.6,8.6,9.2,ICE if j%2==0 else MIST,rad=1.1)
            txt(f,126.3+j*10.4,y,f"{j+1}",6.95,BLUE if j%2==0 else TEAL,ha="center")
        txt(f,210,y,r"$\widehat{Q}("+ "abc"[i]+")$",8.3,c)
    txt(f,3,29,"Contested",7.9,INK,True)
    txt(f,3,17,"position",7.9,INK,True)

    txt(f,250,57,"Wall numbers match across moves",7.35,MID)
    for y,c in [(38,BLUE),(23,TEAL),(8,GOLD)]:
        ax2.plot([233,250],[y,23],lw=.9,color=c)
    card(ax2,251,6,103,34,PAPER_BG,rad=3)
    txt(f,302,29,"Compare with the",7.7,INK,ha="center")
    txt(f,302,17,"weighted mean",7.7,INK,True,ha="center")
    ax2.annotate("",xy=(374,23),xytext=(355,23),arrowprops=dict(arrowstyle="->",lw=.9,color=MID))
    txt(f,380,29,"Update the",7.85,TEAL,True)
    txt(f,380,17,"policy",7.85,TEAL,True)
    save(f,"learning")


def opponents(data):
    f=canvas(221)
    heading(f,3,212,"a","What a history adds")
    heading(f,232,212,"b","How often a choice changes")
    txt(f,3,198,"Tenpai NLL reduction from $L_0$ (× 1,000)",7.6,MID)
    txt(f,232,198,"Replacing the target’s own reader",7.6,MID)
    ax=area(f,23,119,186,70,"x")
    scores=np.array(data["people"]["tenpai"])
    anon=1000*(scores[0]-scores[1])
    own=1000*(scores[0]-np.diag(scores[2:]))
    for i,(u,v) in enumerate(zip(anon,own)):
        y=5-i
        ax.plot([0,u],[y,y],c=AZURE,lw=2.6,alpha=.65)
        ax.plot([u,v],[y,y],c=MID,lw=.85)
        ax.scatter(u,y+.078,s=21,marker="o",fc=BLUE,ec="white",lw=.45,zorder=3)
        ax.scatter(v,y-.078,s=20,marker="D",fc=TEAL,ec="white",lw=.45,zorder=4)
    ax.set(xlim=(-.4,26),xticks=np.arange(0,26,5),ylim=(-.55,5.55),yticks=range(6))
    ax.set_yticklabels(["H6","H5","H4","H3","H2","H1"])
    txt(f,23,98,"●   Current table",7.4,BLUE)
    f.add_artist(Line2D([111/W],[98/f.h],transform=f.transFigure,marker="D",ms=3.4,color=TEAL))
    txt(f,118,98,"With history",7.4,TEAL)
    b=area(f,293,120,146,68,"x")
    b.set(xlim=(0,15),xticks=[0,3,6,9,12,15],yticks=[],ylim=(-.5,3.5))
    b.set_xticklabels(["0","3","6","9","12","15%"])
    for i,task in enumerate(["safest","rule"]):
        t=data["replacements"][task]
        txt(f,232,173.5-34*i,["Safest tile","Full rule"][i],8.2,INK,True)
        for j,key in enumerate(["l1_macro_change_pct","wrong_reader_macro_change_pct"]):
            v=t[key]
            y=3-2*i-j
            c=BLUE if not j else GOLD
            b.barh(y,v,color=ICE if not j else CREAM,height=.78)
            b.plot(t["game_bootstrap_ci95"][key],[y,y],color=c,lw=1.5)
            b.plot([v],[y],color=c,marker="o" if j==0 else "s",ms=3.4)
            b.text(v+.58,y,f"{v:.1f}",ha="left",va="center",color=c,fontsize=7.5)
    txt(f,264,98,"●   Current table",7.4,BLUE)
    txt(f,343,98,"■   Other player’s history",7.4,GOLD)
    hair(f,2,88,446,88)
    heading(f,3,77,"c","Choosing a risk adjustment")
    txt(f,226,77,"Rank gain over the unadjusted policy",7.6,MID)
    z,cross=setting_effects(data["scan"])
    grid=np.asarray(data["scan"]["grid"])
    labs=["Refined","M-CQL","Imitation","Frequent calls","Rare calls","SP-Open"]
    c=area(f,63,13,239,47,None)
    c.spines["bottom"].set_visible(False)
    c.set_xlim(-.5,6.5)
    c.set_ylim(5.5,-.5)
    c.set(xticks=range(7),yticks=range(6))
    c.set_yticklabels(labs)
    c.set_xticklabels([f"{x:+g}".replace("-","−") if x else "0" for x in grid])
    c.tick_params(axis="y",labelsize=7.0)
    cmap=LinearSegmentedColormap.from_list("gain",[ROSE,"#F9FBFA",SEA])
    c.imshow(z,cmap=cmap,vmin=-.078,vmax=.078,aspect="auto",interpolation="nearest")
    for i,j in np.ndindex(z.shape):
        best=(j==int(np.argmax(z[i])))
        c.add_patch(Rectangle((j-.5,i-.5),1,1,fill=False,ec=TEAL if best else "white",
                              lw=.95 if best else .5,zorder=4 if best else 3))
        if best:
            c.scatter(j,i,s=7,color=TEAL,zorder=5)
    txt(f,64,66,"More aggressive",7.1,MID)
    txt(f,301,66,"More cautious",7.1,MID,ha="right")
    txt(f,317,57,"Gains on held-out walls",7.6,INK,True)
    for y,lab,val,cname in [(43,"Separate settings",cross[0],MID),(32,"Shared setting",cross[1],TEAL)]:
        txt(f,317,y,lab,7.55,cname)
        txt(f,438,y,f"{val:+.4f}".replace("-","−"),7.55,cname,True,ha="right")
    d=area(f,318,16,120,5,None)
    d.imshow(np.linspace(-.078,.078,128)[None,:],aspect="auto",cmap=cmap)
    d.set_axis_off()
    for x,t,align in [(318,"−0.078","left"),(378,"0","center"),(438,"+0.078","right")]:
        txt(f,x,7,t,7,MID,ha=align)
    save(f,"opponents")


NAMES={"rl_v1":"Trajectory","it240":"Refined","saint3":"Saint-3","pi0":"Imitation",
       "m298k":"M-Unseen","MortalC":"M-Deep","S42":"M-CQL","m582500":"M-DQN",
       "Clone_Furo":"Frequent calls","Clone_Menzen":"Rare calls"}


def ratings(data):
    f=canvas(271)
    heading(f,3,262,"a","Three copies of one opponent")
    heading(f,228,262,"b","Four different policies")
    txt(f,3,248,"Rows and columns run from highest to lowest rating",7.45,MID)
    txt(f,228,248,"Predictions carried over without refitting",7.45,MID)
    d=data["matrix"]
    ix=sorted(range(10),key=lambda i:-d["ratings"][d["names"][i]])
    names=[d["names"][i] for i in ix]
    matrix=np.array(d["outcomes"])[np.ix_(ix,ix)]
    a=area(f,70,113,126,126,None)
    a.spines["bottom"].set_visible(False)
    cmap=LinearSegmentedColormap.from_list("gap",["#C96E5D","#F3CDC0","#F9FAF8","#ADD7CA","#349082"])
    a.imshow(matrix,cmap=cmap,vmin=-.10,vmax=.10,interpolation="nearest")
    for i in range(10):
        a.add_patch(Rectangle((i-.5,i-.5),1,1,fc="#E5EBEB",ec="white",lw=.5))
        a.plot([i-.2,i+.2],[i,i],lw=.55,c=MID)
        a.axhline(i-.5,color="white",lw=.55)
        a.axvline(i-.5,color="white",lw=.55)
    a.set(xticks=range(10),yticks=range(10),xticklabels=range(1,11))
    a.set_yticklabels([str(i+1)+"  "+NAMES[n] for i,n in enumerate(names)])
    for side in [a.get_yticklabels(),a.get_xticklabels()]:
        for t,n in zip(side,names):
            t.set_color(GOLD if n in d["external"] else BLUE)
    cb=area(f,201,113,5,126,None)
    cb.imshow(np.linspace(1,-1,100)[:,None],aspect="auto",cmap=cmap,interpolation="nearest")
    cb.set_axis_off()
    for x,t,c in [(3,"●  Imitation family",BLUE),(72,"●  Mortal family",GOLD)]:
        txt(f,x,94,t,7.15,c)
    txt(f,208,94,"−0.10 to +0.10",7.05,MID,ha="right")
    b=area(f,267,116,174,121,"both")
    b.set(xlim=(-.071,.071),ylim=(-.094,.094),xticks=[-.06,-.03,0,.03,.06],
          yticks=[-.08,-.04,0,.04,.08])
    b.plot([-.071,.071],[-.071,.071],ls=(0,(3,2)),color=MID,lw=.9)
    for focal in (False,True):
        xy=np.array([(x,y) for row in data["mixed"]
                     for name,x,y in zip(row["lineup"],row["predicted"],row["observed"])
                     if (name=="it240")==focal])
        b.scatter(*xy.T,s=17 if focal else 13,marker="o",
                  color=TEAL if focal else "#93A8B8",alpha=.95 if focal else .67,
                  lw=.45,edgecolors="white",label="Refined" if focal else "Other seats")
    b.set_ylabel("Observed advantage (ranks)",labelpad=2)
    b.set_xlabel("Predicted advantage (ranks)",labelpad=3)
    b.legend(loc="upper left",borderaxespad=.25,fontsize=7.0,handlelength=1.1)
    hair(f,2,84,446,84)
    heading(f,3,73,"c","Refined and trajectory policies at the same table")
    txt(f,3,51,"Other two seats vary.",7.85,MID)
    txt(f,3,37,"Numbers identify lineups.",7.85,MID)
    txt(f,3,19,"Rank gain",7.5,MID)
    txt(f,3,8,"Refined minus trajectory",7.5,MID)
    together=co_seated(data)
    c=area(f,141,16,297,46,"y")
    c.set(xlim=(.35,11.65),ylim=(-.023,.064),xticks=range(1,12),yticks=[-.02,0,.02,.04,.06])
    c.set_yticklabels(["−.02","0",".02",".04",".06"])
    c.set_xticklabels([str(int(z)) for z in together[:,0]])
    c.axhline(0,color=MID,lw=.8)
    c.spines["bottom"].set_visible(False)
    for i,(_,g) in enumerate(together,1):
        col=TEAL if g>0 else RUST
        c.vlines(i,0,g,color=col,lw=1.6)
        c.plot(i,g,"o",ms=4.5,color=col,mec="white",mew=.5)
    txt(f,438,73,"10 of 11 gaps positive",7.5,TEAL,True,ha="right")
    save(f,"ratings")


def rules(data):
    f=canvas(273)
    heading(f,3,264,"a","Who can bet in Kuhn poker?")
    heading(f,232,264,"b","Passing penalties in Hearts")
    txt(f,3,249,"Share of variation left by the rating fit",7.6,MID)
    txt(f,232,249,"Root mean square residual (ranks)",7.6,MID)
    a=area(f,84,177,126,56,"x")
    a.set(xticks=[0,.2,.4,.6,.8],xticklabels=["0","20","40","60","80%"],
          yticks=[],xlim=(0,.82),ylim=(-.6,2.6))
    a.spines["bottom"].set_visible(False)
    for i,(v,lab,col) in enumerate(zip(data["betting"],["Original rules","Strong cards only","Flat betting fee"],[MID,TEAL,RUST])):
        y=2-i
        txt(f,3,222.5-i*17.5,lab,7.95,col,True)
        a.plot([0,v],[y,y],color=col,alpha=.52,lw=3.5)
        a.plot([v],[y],"o",ms=5.5,color=col,mec="white",mew=.55)
        a.text(v+.026,y,"{:.1%}".format(v),fontsize=7.7,color=col,va="center",weight="bold")
    txt(f,3,154,"Only the eligibility rule removes weak-card bets.",7.6,MID)
    b=area(f,257,177,184,61)
    b.set(ylim=(0,.09),xlim=(-.05,3.08),xticks=[0,.5,1,1.5,2,2.5,3],yticks=[0,.03,.06,.09])
    for name,label,col,m in [("anchored_br","Two fixed",GOLD,"s"),("full_br","All adapt",TEAL,"o")]:
        r=data["hearts"][name]
        x,y,z,status=zip(*r)
        b.plot(x,y,color=col,lw=1.25,marker=m,ms=4.5,mec="white",mew=.45,label=label)
        for cx,cy,st in zip(x,y,status):
            if st!="fixed_point":
                b.plot(cx,cy,marker=m,ms=4,mec=col,mfc="white",mew=.8,zorder=5)
    b.axvspan(2,3.08,color=MIST,zorder=0)
    b.text(2.52,.052,"No voluntary\npasses",ha="center",va="center",color=TEAL,fontsize=7.1)
    b.legend(loc="upper right",ncol=2,borderaxespad=0,fontsize=7.0)
    txt(f,349,154,"Cost per penalty point passed",7.5,MID,ha="center")
    hair(f,2,143,446,143)
    heading(f,3,132,"c","Same matches, different rewards")
    heading(f,232,132,"d","Combining matches before ranking")
    txt(f,3,117,"Change in corrected RMS (standardized)",7.45,MID)
    txt(f,232,117,"Share of variation left by the rating fit",7.6,MID)
    c=area(f,78,23,133,85,"x")
    c.set(xlim=(-.016,.023),ylim=(-.5,7.5),yticks=[],xticks=[-.01,0,.01,.02])
    c.set_xticklabels(["−0.01","0","+0.01","+0.02"])
    c.spines["bottom"].set_visible(False)
    c.axvline(0,color=MID,ls=(0,(2.5,2.5)),lw=.75)
    for j,(key,lab) in enumerate([("last_avoid","Last place only"),("saint3","Saint-3"),("concave_rank","Bottom-heavy"),
                                 ("sym_rank","Equal rank gaps"),("mleague","M-League"),("convex_rank","Top-heavy"),
                                 ("raw_points","Raw points"),("top_only","First place only")]):
        v,l,r=data["settlement"][key]
        col=RUST if l>0 else (TEAL if r<0 else MID)
        c.plot([l,r],[7-j,7-j],lw=1.45,c=col,alpha=.73)
        c.scatter([v],[7-j],marker="D" if key=="sym_rank" else "o",color=col,s=22,
                  edgecolors="white",linewidths=.55,zorder=4)
        txt(f,3,102.7-j*10.625,lab,7.55,col,key=="sym_rank")
    txt(f,80,5,"Smaller",7.25,TEAL)
    txt(f,211,5,"Larger",7.25,RUST,ha="right")
    ax=area(f,257,23,183,85)
    x,y,z=np.array(data["horizon"]).T
    ax.set(xlim=(.8,59),ylim=(.0075,.053),yticks=[.02,.03,.04,.05],yticklabels=["2%","3%","4%","5%"])
    ax.set_xscale("log")
    ax.set_xticks([1,2,5,10,20,50],labels=["1","2","5","10","20","50"])
    ax.minorticks_off()
    for v,label,col,m in [(y,"Ranks",BLUE,"o"),(z,"Normal quantiles",GOLD,"s")]:
        ax.plot(x,v,color=col,marker=m,mec="white",mew=.45,ms=4.3,lw=1.25,label=label)
    ax.text(18,.039,"Ranks",fontsize=7.6,color=BLUE,weight="bold",ha="center")
    ax.text(15,.0116,"Normal quantiles",fontsize=7.6,color=GOLD,weight="bold",ha="center")
    txt(f,349,5,"Matches per settlement (log scale)",7.5,MID,ha="center")
    save(f,"rules")


# The supplementary data panels use the type and color conventions of Figs. 3--5.
DARK, LABEL, AXIS, GRID = "#1b2440", "#526477", "#8495ab", "#e0e6ef"
JADE, ORANGE, PINK, FRESH = "#009e80", "#ef7a1e", "#f0287f", "#428af8"
SSTYLE = {
    "text.color": DARK, "axes.edgecolor": DARK, "axes.labelcolor": DARK,
    "xtick.color": DARK, "ytick.color": DARK, "axes.spines.left": True,
    "xtick.major.size": 2.2, "ytick.major.size": 2.2,
    "xtick.major.width": .55, "ytick.major.width": .55, "axes.linewidth": .55,
    "axes.labelsize": 7.8, "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
    "xtick.major.pad": 2.4, "ytick.major.pad": 2.4,
}


def panel(f, x, tag, title):
    txt(f, x, f.h-9, tag, 10, DARK, True)
    txt(f, x+14, f.h-9, title, 8.3, DARK, True)


@mpl.rc_context(SSTYLE)
def calibration(data):
    f = canvas(154)
    for j,(task,title,maximum) in enumerate([("tenpai","Ready hand",100),
                                             ("ron","Legal win on a discard",12)]):
        left = 3 + 225*j
        panel(f, left, "ab"[j], title)
        ax = area(f, left+40, 32, 168, 98, None)
        ticks = np.arange(5)*maximum/4
        ax.set(xlim=(-.023*maximum,maximum*1.035), ylim=(-.038*maximum,maximum*1.065),
               xticks=ticks, yticks=ticks)
        ax.grid(axis="y", lw=.4, color=GRID)
        ax.plot([0,maximum],[0,maximum],lw=.8,color=AXIS,ls=(0,(3.4,2.2)))
        for key,lab,col,m in [("ai","Programs",ORANGE,"s"),("human","Humans",JADE,"o")]:
            u,v = np.array(data["calibration"][key][task]).T*100
            ax.plot(u,v,marker=m,color=col,lw=1.25,mec=col,mew=.85,
                    ms=4.25 if key=="ai" else 3.6,mfc="white" if key=="ai" else col,label=lab)
        ax.set_ylabel("Observed frequency (%)",labelpad=3.5)
        ax.set_xlabel("Mean prediction (%)",labelpad=4)
        if task=="tenpai":
            ax.legend(loc="upper left",fontsize=7.5,borderaxespad=.45)
        else:
            point = np.array(data["calibration"]["ai"][task][-1])*100
            ax.annotate(f"Programs, highest bin\n{point[0]:.1f}% predicted, {point[1]:.1f}% observed",
                        xy=point, xytext=(.35,10.35), fontsize=7.15, color=DARK,
                        va="center", linespacing=1.28,
                        arrowprops={"arrowstyle":"-","color":ORANGE,"lw":.75,
                                    "connectionstyle":"angle,angleA=0,angleB=143","shrinkB":3})
    save(f,"calibration")


@mpl.rc_context(SSTYLE)
def comparisons(data):
    f = canvas(173)
    panel(f,3,"a","Gain after paired training")
    panel(f,232,"b","Gain after training against frequent callers")
    txt(f,17,149,r"$\pi_{\mathrm{sym}}$ compared with $\pi_{\mathrm{rl}}$",8.3,LABEL)
    txt(f,246,149,r"$q_{\mathrm{imit}}$ compared with $\pi_0$",8.3,LABEL)
    gains,mean,interval = matched(data)
    names = {**NAMES,"it240":r"$\pi_{\mathrm{sym}}$","rl_v1":r"$\pi_{\mathrm{rl}}$",
             "pi0":r"$\pi_0$","saint3":"Saint-3"}
    for j,left in enumerate([3,232]):
        if j==0:
            vals=gains
            labs=data["same_trio"]["opponents"]
        else:
            h=next(x for x in data["challengers"] if "q_g1a" in x["names"])
            mtx=np.array(h["matrix"])
            base=h["names"].index("pi0")
            vals=np.delete((mtx[-1]-mtx[base])[:-1],base)
            labs=[k for k in h["names"] if k not in ("q_g1a","pi0")]
        ax=area(f,left+67,30,141,108,None)
        ax.set(yticks=[],ylim=(-.5,8.5),xlim=(-.077,.112),xticks=[-.05,0,.05,.1])
        assert np.min(vals)>-.077 and np.max(vals)<.112
        ax.set_xticklabels(["−0.05","0","+0.05","+0.10"])
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x",lw=.4,color=GRID)
        ax.axvline(0,color=LABEL,lw=.75,zorder=1)
        for i,idx in enumerate(np.argsort(vals)):
            y=i+1-j
            v=vals[idx]
            target=(j==1 and labs[idx]=="Clone_Furo")
            col=PINK if target else (JADE if v>0 else ORANGE)
            ax.plot([0,v],[y,y],lw=1.9,color=col,alpha=.72)
            ax.plot(v,y,marker="D" if target else "o",ms=5.2,color=col,mew=.55,mec="white")
            txt(f,left,30+12*(y+.5),names[labs[idx]],7.55,DARK,target)
        if j==0:
            ax.axhline(.5,lw=.6,color=GRID)
            ax.plot(interval,[0,0],lw=1.35,color=FRESH)
            ax.plot(mean,0,marker="s",ms=4.6,color=FRESH)
            txt(f,left,36,"Mean [95% CI]",7.35,DARK,True)
        ax.set_xlabel("Gain in places",labelpad=3.5)
    save(f,"comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels", nargs="*")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    data = read(SNAPSHOT)
    for func in (choice,threshold,training,opponents,ratings,rules,calibration,comparisons):
        if not args.panels or func.__name__ in args.panels:
            func(data)
