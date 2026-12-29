"""Fig. 2. Run python draw.py en (paper), python draw.py zh or python draw.py both.
Schematic only. Nodes illustrate later decisions, not data or time intervals.
"""
import sys
from pathlib import Path
from xml.dom import minidom

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Polygon
from matplotlib.path import Path as Curve
from matplotlib.text import Text
import numpy as np

OUT = Path(__file__).resolve().parent
W, H = 448, 284                   # bp at the manuscript's 158 mm column width
INK, BODY, MUTED = "#1C2C43", "#304A60", "#536981"
SLATE, HAIR = "#879EB7", "#CBD9E3"
ORANGE, WARM = "#E89449", "#AB521C"
GREEN, JADE = "#24AF9C", "#087569"
BLUE, IRIS, RUST = "#446998", "#625792", "#9E4438"
mpl.rcParams.update({
    "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "paired-walls",
    "mathtext.fontset": "stix", "font.size": 7.4, "text.color": INK,
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "axes.unicode_minus": True, "figure.facecolor": "white",
})
fonts = {f.name for f in fm.fontManager.ttflist}
def family(names):
    return next((n for n in names if n in fonts), names[-1])

class OutlinedText(Text):
    """Keep math and tile glyphs portable in SVG. Regular labels are editable."""
    def draw(self, renderer):
        with mpl.rc_context({"svg.fonttype": "path"}):
            super().draw(renderer)

def group_svg(svg, groups, title_text, desc):
    """Name independently movable groups and keep glyphs in shared defs."""
    doc = minidom.parse(str(svg))
    root, ns = doc.documentElement, doc.documentElement.namespaceURI
    for tag, contents in (("title", title_text), ("desc", desc)):
        node = doc.createElementNS(ns, tag)
        node.appendChild(doc.createTextNode(contents))
        root.insertBefore(node, root.getElementsByTagName("metadata")[0])
    axes = next(g for g in root.getElementsByTagName("g") if g.getAttribute("id") == "axes_1")
    nodes = [n for n in axes.childNodes if n.nodeType == n.ELEMENT_NODE]
    defs = root.getElementsByTagName("defs")[0]
    for font in list(axes.getElementsByTagName("defs")):
        for part in list(font.childNodes):
            defs.appendChild(part)
        font.parentNode.removeChild(font)
    for name in groups:
        group = doc.createElementNS(ns, "g")
        group.setAttribute("id", name)
        for node in nodes:
            if node.getAttribute("id").startswith(name + "-"):
                group.appendChild(node)
        assert group.hasChildNodes()
        axes.appendChild(group)
    assert all(n.parentNode != axes for n in nodes)
    svg.write_bytes(doc.toxml(encoding="utf-8"))

def draw(zh):
    def t(en, cn):
        return cn if zh else en
    sans = family(["Arial", "Liberation Sans", "DejaVu Sans"])
    cjk = family(["Microsoft YaHei", "Noto Sans CJK SC", "SimHei"])
    glyph = family(["KaiTi", "STKaiti", "STSong", cjk])
    fig = plt.figure(figsize=(W/72, H/72), dpi=216)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
    ax.axis("off")
    def text(x, y, s, size=7.4, color=INK, bold=False, align="center", tile=False):
        cn = any("\u3400" <= i <= "\u9fff" for i in s)
        font = glyph if tile and cn else (cjk if cn else sans)
        kind = OutlinedText if tile or "$" in s else Text
        obj = kind(x, y, s, ha=align, va="center", fontsize=size, fontfamily=font,
                   color=color, weight="bold" if bold else "normal", zorder=6)
        ax.add_artist(obj)
    def line(x, y, X, Y, color=SLATE, width=.7, tip=False, dash=None, z=3):
        if tip:
            dx, dy = X-x, Y-y
            dx, dy = np.array([dx,dy])/np.hypot(dx,dy)
            u, v = X-3.9*dx, Y-3.9*dy
            ax.add_patch(Polygon([(X,Y),(u-1.85*dy,v+1.85*dx),(u+1.85*dy,v-1.85*dx)],
                                 facecolor=color, edgecolor="none", zorder=z))
            X, Y = X-3*dx, Y-3*dy
        ax.plot([x,X], [y,Y], color=color, lw=width, zorder=z, ls=dash or "-")
    def box(x,y,w,h,fill,opacity=1,r=1.8,edge="none",lw=.45,z=1):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",
                     facecolor=mpl.colors.to_rgba(fill,opacity), edgecolor=edge,lw=lw,zorder=z))
    def dot(x,y,r,color,edge="white",lw=.6):
        ax.add_patch(Circle((x,y),r,facecolor=color,edgecolor=edge,lw=lw,zorder=4))
    def arrow(x,y,X,Y,color=SLATE,width=.8):
        line(x,y,X,Y,color,width,True)
    def path(d,c=SLATE,lw=.7,dash="-"):
        pts, codes = [], []
        for a in d:
            n = len(a)//2
            pts.extend(zip(a[::2],a[1::2]))
            codes.extend([Curve.MOVETO if not codes else [0,Curve.LINETO,Curve.CURVE3,Curve.CURVE4][n]]*n)
        ax.add_patch(PathPatch(Curve(pts,codes),lw=lw,ls=dash,edgecolor=c,fill=False,zorder=3))
    def tile(x,y,east=False,w=14):
        # As in Fig. 1, the five uses a digit and a character-suit mark.
        h=w*1.33
        box(x-w/2,y-h/2+1.15,w,h,"#C5D6D5",r=1.6,z=3)
        box(x-w/2,y-h/2,w,h,"#FFFEFB",r=1.6,edge="#90A8AF",lw=.55,z=4)
        if east:
            text(x,y,t("E","東"),w*.62,INK,not zh,tile=True)
        else:
            text(x,y-h*.225,"5",w*.53,RUST,True,tile=True)
            text(x,y+h*.209,"萬",w*.56,RUST,tile=True)
    def title(x,y,letter,name,color):
        text(x,y-.4,letter,9.9,INK,True,"left")
        text(x+12,y,name,8.5,color,True,"left")
    groups = []
    def panel(name):
        groups.append(name)
        for i, item in enumerate([*ax.patches, *ax.lines, *ax.texts]):
            if not item.get_gid():
                item.set_gid(f"{name}-{i}")
                item.set_clip_on(False)

    # Peripheral return paths are alternatives, never an addition of two losses.
    amber, jade = "#D98538", "#159887"
    apricot, mint, lilac = "#FFE2BF", "#C5F0E5", "#DCD8F5"
    violet = "#8C82B4"
    path([(20,216),(9,216),(4,216,4,211),(4,9),(4,4,9,4),(193,4),(198,4,198,9)], ORANGE, .85)
    arrow(198,8,198,12,ORANGE)
    path([(425,216),(439,216),(444,216,444,211),(444,9),(444,4,439,4),
          (251,4),(246,4,246,9)], GREEN,.85)
    arrow(246,8,246,12,GREEN)
    panel("policy-updates")

    # The search is a function of I. The direct input also reaches the policy.
    box(14,12,98,26,"#DAE9FD",.51,2.7)
    text(59,19.5,t("Player’s view","玩家观测"),7.95,BLUE,True)
    text(59+(29 if not zh else 20),19.2,r"$I$",10.4,BLUE)
    text(63,30.4,t("Hand, scores, public actions","手牌、点数、公开行动"),7.2,BODY)
    line(112,25,118,25,SLATE,.78)
    dot(119,25,1.7,SLATE,"white",.4)
    path([(119,25),(119,22),(119,18.3,123,18.3),(163,18.3)])
    arrow(162,18.3,174,18.3)
    path([(119,25),(119,28),(119,32,123,32),(126,32)])
    box(126,25,36,14,"#DFECFB",.91,1.8)
    text(144,32,t("Search","单人搜索"),7.3,BLUE)
    arrow(163,32,174,32)
    box(176,12,109,26,"#B7CFF3",.4,2.7)
    text(206,25,t("Policy network","策略网络"),7.7,BLUE,True)
    line(236,18,236,32,"#ADC5DE",.54)
    text(260,24.7,r"$\pi_{\rm old}(\cdot\mid I)$",10.55,INK)
    arrow(287,25,307,25)
    box(309,12,124,26,"#DAE9FD",.45,2.7)
    text(333,25,t("Discards","候选弃牌"),7.75,BODY,True)
    tile(363,24.5,False,13.7)
    text(377,25,r"$a$",10)
    tile(402,24.5,True,13.7)
    text(416,25,r"$b$",10)
    path([(383,38),(383,41),(383,44,380,44),(96,44),(91,44,91,47)],SLATE,.7)
    dot(302,44,1.75,SLATE,"white",.3)
    arrow(91,47,91,52,amber)
    arrow(302,45.8,302,52,jade)
    panel("observation-and-policy")

    # a. The critic observes all four hands at training time. Its values go to GAE.
    box(14,53,149,95,apricot,.25,3.4)
    title(21,62,"a",t("Match results","比赛结果"),WARM)
    text(48,81,t("All four hands","四家手牌"),7.25,BODY)
    arrow(48,89,48,98,ORANGE)
    box(21,99,54,28,apricot,.8,2.3)
    text(48,107,t("Critic","局内价值网络"),7.65,WARM,True)
    text(48,119,r"$V_t,\,V_{t+1},\,\ldots$",9,INK)
    text(119,81,t("Move played","实际弃牌"),7.25,BODY)
    tile(113,96.7,False,11.6)
    text(126,96.7,r"$a$",10,WARM)
    line(113,108,113,137,amber,.98)
    for y in (110,119,128):
        dot(113,y,2.22,"white",amber,.94)
    box(110.8,134.8,4.4,4.4,amber,1,.4,z=4)
    line(113,140,113,149,amber,.64,dash=(0,(1.5,1.7)))
    arrow(113,149,113,155,amber,.7)
    panel("a-match-results")

    # b. Resample the wall at the same complete position. Each wall forks into two moves.
    box(171,53,262,95,mint,.22,3.4)
    title(178,62,"b",t("Paired continuations","配对续打"),JADE)
    text(426,62,t("Fixed hands and history","固定四家手牌与此前行动"),7.1,BODY,False,"right")
    path([(214,77),(214,74,219,74),(384,74),(390,74,390,77)],jade,.74)
    dot(297,74,2.25,JADE)
    for i,(x,k,tint,c) in enumerate([(214,"1","#C4EBE0","#187F71"),(297,"2","#C2DCFA","#4576AA"),
                                     (390,"K","#DEDAF9","#7A68A9")]):
        box(x-33,81,66,63,tint,.5,2.8)
        arrow(x,76.4,x,81,jade,.64)
        text(x,87.8,t("Wall ","牌山 ")+k,7.3,c,True)
        path([(x-16,98.5),(x-16,94.6,x-12,94.6),(x+12,94.6),(x+16,94.6,x+16,98.5)],c,.83)
        dot(x,95,1.67,c,"white",.45)
        for j,dx in enumerate((-16,16)):
            xx=x+dx
            text(xx,105.1,[r"$a$",r"$b$"][j],9.3,INK)
            stop=[[137,130],[123,137],[137,123]][i][j]
            line(xx,111.4,xx,stop,c,.8)
            for yy in range(114,stop-3,7):
                dot(xx,yy,1.7,"white",c,.82)
            box(xx-1.86,stop-1.86,3.72,3.72,c,1,.3,z=4)
            line(xx,stop+2.8,xx,149,c,.64,dash=(0,(1.5,1.7)))
            arrow(xx,149,xx,155,c,.68)
    for dx in (-4,0,4):
        dot(344+dx,113,.78,JADE,"none")
    panel("b-paired-continuations")

    # Evaluate each trajectory independently with the shared predictor.
    # The simulator supplies the actual match payoff at a terminal boundary.
    box(68,155,365,25,lilac,.54,2.8)
    text(111,167.5,t("Hand-end standings","局末点数情况"),7.15,BODY)
    arrow(149,167.5,162,167.5,violet)
    box(164,159,89,17,"#BDB4E7",.32,2.2)
    text(208.5,167.5,t("Shared rank predictor","共用顺位预测器"),7.45,IRIS,True)
    arrow(255,167.5,267,167.5,violet)
    text(301,167.5,t("Finish probabilities","名次分布"),7.12,BODY)
    arrow(335,167.5,360,167.5,violet)
    text(347,161.6,r"$U$",8.8,IRIS)
    text(397,167.5,t("Expected payoff","期望收益"),7.5,IRIS,True)
    panel("shared-rank-predictor")

    # Both the critic values and hand reward feed GAE. Separate PPO returns.
    path([(48,128),(48,186),(48,190,52,190),(115,190),(119,190,119,194)],amber,.8)
    arrow(119,194,119,205,amber)
    arrow(145,180.5,145,205,amber)
    text(170,190,t("Hand reward","本局奖励"),7.05,WARM)
    box(14,201,149,31,apricot,.24,2.6)
    box(111,206,45,20,"#FFE2BD",.87,2)
    text(133.5,216,"GAE",7.7,WARM,True)
    arrow(110,216,101,216,amber)
    text(81,216,r"$\widehat A_{\rm GAE}(a)$",10.0,INK)
    arrow(61,216,52,216,amber)
    box(20,206,31,20,"#FFD09C",.65,2)
    text(35.5,216,"PPO",7.65,WARM,True)
    arrow(211,180.5,211,201,jade)
    text(242,190,r"$G_k(a),\,G_k(b)$",9.55,JADE)
    box(171,201,262,31,mint,.34,2.5)
    text(211,209,t("Mean over walls","跨牌山取均值"),7.2,JADE,True)
    text(211,222,r"$\widehat Q(a),\,\widehat Q(b)$",9.7,INK)
    arrow(248,216,266,216,jade)
    text(316,209,t("Subtract weighted mean","减去加权均值"),7.2,JADE,True)
    text(316,222,r"$\widehat A^{\rm pair}(a),\,\widehat A^{\rm pair}(b)$",10,INK)
    arrow(367,216,388,216,jade)
    box(390,206,35,20,"#A4E5D5",.7,1.9)
    text(407.5,216,"PPO",7.65,JADE,True)
    panel("advantages")

    # c. The two starts of paired training are distinct. The branches are not sequential.
    line(2,240,446,240,HAIR,.55)
    title(3,251,"c",t("Training paths","训练路线"),BODY)
    text(31,265,t("Human play","人类牌谱"),7.45,BODY)
    arrow(55,265,108,265,SLATE,.85)
    box(64,260,33,10,"white",1,0,z=4)
    text(80.5,265,t("Imitation","模仿学习"),7.15,MUTED)
    text(118,264,r"$\pi_0$",11.3,INK)
    line(127,265,136,265,SLATE,.84)
    for y,signal,color,accent in [(252,t("Match results","比赛结果"),ORANGE,WARM),
                                  (276,t("Paired continuations","配对续打"),GREEN,JADE)]:
        off = 4 if y < 265 else -4
        path([(136,265),(136,y+off),(136,y,140,y),(150,y)],color,.92)
        arrow(150,y,251,y,color,.92)
        gap = (54 if y==252 else 77) if not zh else 39
        box(192-gap/2,y-5,gap,10,"white",1,0,z=4)
        text(192,y,signal,7.25,accent,True)
    dot(136,265,1.72,SLATE,"white",.44)
    text(265,251,r"$\pi_{\rm rl}$",11.2,INK)
    arrow(279,252,408,252,GREEN,.92)
    gap = 40 if zh else 78
    box(342-gap/2,247,gap,10,"white",1,0,z=4)
    text(342,252,t("Paired continuations","配对续打"),7.25,JADE,True)
    text(427,251,r"$\pi_{\rm sym}$",11.3,INK)
    text(260,276,t("8 runs, 7 scoring rules","8 次训练，7 种计分规则"),7.5,BODY,False,"left")

    panel("c-training-paths")
    name = OUT/("method_zh" if zh else "method")
    for ext in ("svg", "pdf", "png"):
        fig.savefig(name.with_suffix("."+ext), dpi=360, facecolor="white",
                    metadata={"Date":None} if ext=="svg" else None)
    svg = name.with_suffix(".svg")
    title_text = t("Learning from match results and paired continuations", "从比赛结果与配对续打中学习")
    desc = t("The policy sees only the player's observations. One trajectory or paired continuations "
             "supply hand-end standings to a shared rank predictor. The two methods give PPO "
             "feedback on the played move or on each candidate, respectively.",
             "策略只能看到玩家的观测信息。实际对局或配对续打将局末信息送入同一个顺位预测器。"
             "两条训练路线分别根据所选动作或各候选动作的优势更新策略。")
    group_svg(svg, groups, title_text, desc)
    plt.close(fig)

if __name__ == "__main__":
    lang = sys.argv[1] if len(sys.argv)>1 else "zh"
    if lang in ("en","both"): draw(False)
    if lang in ("zh","both"): draw(True)
