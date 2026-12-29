"""Figure 3. Run python draw.py en for the paper, python draw.py for Chinese."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- colors, change them here
# Cool hues are M-Deep's tile, warm hues the rule's. Panel b keeps to sage and lavender, so no color means two things.
# Everything is one hue laid on white with transparency. To make the figure paler or stronger, change the alphas only.
INK, TEXT, GREY, AXIS = '#526477', '#1b2440', '#556882', '#8495ab'
# The fills are close in lightness and vividness, so none stands out. LABEL holds the same hues, darker, for text.
CLOUDS = {('win', 'deep'): '#4aafb2', ('win', 'rule'): '#e6a66b', ('deal', 'deep'): '#79a3dd', ('deal', 'rule'): '#da88a8'}
SAGE, LAVENDER = '#8fb897', '#a897d7'
LABEL = {'#4aafb2': '#078488', '#e6a66b': '#aa6628', '#79a3dd': '#4c79b0', '#da88a8': '#ad5e7e', SAGE: '#4e7e5a', LAVENDER: '#7360a2'}
WASH, EDGE = .145, .84                                               # background of a cloud, its outline
DOTS = {'quiet': (.26, .05, .255), 'riichi': (.5, .09, .415)}         # size, alpha at 1,000 points, alpha at 16,000
# panel b: name in forms.json, Chinese, English, hue
FORM = [('sum',    '逐项\n加权',   'Weighted\nsum', SAGE),
        ('curves', '各项\n可弯曲', 'Own\ncurves',   SAGE),
        ('pairs',  '两两\n配合',   'Pairs',         LAVENDER),
        ('tile',   '整张牌',       'Whole\ntile',   LAVENDER),
        ('table',  '整手牌',       'Whole\nhand',   LAVENDER)]
BAR = {'quiet': .16, 'riichi': .48}                                # alpha of the bars
# ----------------------------------------------------------------

HERE = Path(__file__).resolve().parent; DATA = HERE; EN = 'en' in sys.argv[1:]; t = lambda zh, en: en if EN else zh
mpl.rcParams.update({'font.family': 'Arial' if EN else 'Microsoft YaHei', 'font.size': 7.2, 'text.color': TEXT, 'axes.edgecolor': TEXT, 'axes.labelcolor': TEXT, 'xtick.color': TEXT, 'ytick.color': TEXT, 'axes.linewidth': .55, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
                     'xtick.major.width': .5, 'ytick.major.width': .5, 'xtick.major.size': 2, 'ytick.major.size': 2, 'xtick.major.pad': 2, 'ytick.major.pad': 2, 'axes.labelpad': 2.5, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
rgba = mpl.colors.to_rgba
X = np.linspace(1, 18.25, 240); g = np.random.default_rng(3); norm = mpl.colors.LogNorm(1000, 16000)


def page(w, h):
    f = plt.figure(figsize=(w / 72, h / 72), dpi=400)
    return f, lambda x, y, a, b, **k: f.add_axes([x / w, y / h, a / w, b / h], **k), lambda x, y, s, **k: f.text(x / w, y / h, s, **k)


def save(f, name):
    f.canvas.draw(); r = f.canvas.get_renderer(); seen = []
    for x in f.findobj(mpl.text.Text):
        if x.get_text().strip() and x.get_visible():
            b = x.get_window_extent(r)
            if b.x0 < -1 or b.x1 > f.bbox.width + 1 or b.y0 < -1 or b.y1 > f.bbox.height + 1: print('outside', name, repr(x.get_text()))
            for s, q in seen:
                if min(b.x1, q.x1) - max(b.x0, q.x0) > 2 and min(b.y1, q.y1) - max(b.y0, q.y0) > 4: print('overlap', name, repr(s), repr(x.get_text()))
            seen.append((x.get_text(), b))
    for e in ('png', 'pdf'):
        f.savefig(HERE / f"{name}{'' if EN else '_zh'}.{e}", facecolor='white')


def shape(v, h=.6): q = np.r_[v, 2 - v, 36.5 - v]; return np.array([np.exp(-.5 * ((p - q) / h) ** 2).sum() for p in X]) / (h * (2 * np.pi) ** .5)


z = np.load(DATA / 'hands.npz'); W, H = 448, 236; f, at, tx = page(W, H); SMALL = 6.5
for j, (s, name) in enumerate((('quiet', t('没有明显威胁', 'No visible threat')), ('riichi', t('有人立直', 'Opposing riichi')))):
    S = {(e, w): shape(z[f'{s}_{e}_{w}_turn']) for e in ('win', 'deal') for w in ('deep', 'rule')}; top = max(v.max() for v in S.values()) * 1.06
    for i, e in enumerate(('win', 'deal')):
        a = at(20 + 128 * j, 133 - 88 * i, 105, 82); a.set(xlim=(1, 18.25), ylim=(-top, top), xticks=[1, 6, 12, 18], yticks=[])
        for p in ('left', 'bottom'): a.spines[p].set_visible(False)
        a.tick_params(axis='x', length=2 if i else 0, color=AXIS)
        if not i: a.set_xticklabels([])
        for w, sg in (('deep', 1), ('rule', -1)):
            hue = CLOUDS[e, w]; size, thin, thick = DOTS[s]; v, p = z[f'{s}_{e}_{w}_turn'], abs(z[f'{s}_{e}_{w}']); o = np.argsort(p + g.uniform(0, 3000, len(p))); y = S[e, w]; a.fill_between(X, 0, sg * y, color=hue, alpha=WASH, lw=0, zorder=1)
            dots = np.tile(rgba(hue), (len(v), 1)); dots[:, 3] = thin + (thick - thin) * np.clip(norm(p), 0, 1)
            a.scatter((v + g.uniform(-.125, .125, len(v)))[o], (sg * np.interp(v, X, y) * g.uniform(.03, .975, len(v)))[o], s=size, c=dots[o], lw=0, rasterized=True, zorder=2); a.plot(X, sg * y, color=hue, alpha=EDGE, lw=.5, zorder=3)
            # One shared label at the midline, flanked by the counts in each column.
            anchor=174-88*i+sg*27.2
            if j==0:
                tx(136.5,anchor, 'M-Deep' if sg>0 else t('规则','Rule'), ha='center',
                   va='center',color=GREY,fontsize=6.4)
            tx(120.5 if j==0 else 152.5,anchor, f'{len(v):,}',ha='right' if j==0 else 'left',
               va='center',color=LABEL[hue],fontsize=7.7)
        a.plot(X, -S[e, 'deep'], color=INK, alpha=.84, lw=.52, ls=(0, (3.5, 2.45)), zorder=4); a.axhline(0, color='white', lw=1, zorder=3)
    tx(72.5 + 128 * j, 226.5, name, ha='center', va='center', fontsize=7.5)
for y, s in ((174, t('只有一方和牌', 'Only one side wins')), (86, t('只有一方放铳', 'Only one side deals in'))): tx(9, y, s, rotation=90, ha='center', va='center', fontsize=7.0)
tx(136.5, 24.5, t('打出这张牌时的巡目', 'Turn of the discard'), ha='center', va='center')
f.add_artist(mpl.lines.Line2D([20 / W, 34 / W], [10 / H] * 2, color=INK, alpha=.84, lw=.52, ls=(0, (3.5, 2.45)))); tx(38, 10, t('M-Deep 的轮廓（翻到下方）', "M-Deep's outline, mirrored"), va='center', fontsize=SMALL, color=GREY)
b = f.add_axes([187 / W, 7.8 / H, 38 / W, 4.4 / H]); b.imshow(np.linspace(0, 1, 64)[None], aspect='auto', cmap=mpl.colors.LinearSegmentedColormap.from_list('c', ['#eef0f2', '#a9b1b9'])); b.axis('off'); tx(184, 10, t('1,000 点', '1,000 points'), ha='right', va='center', fontsize=SMALL, color=GREY); tx(228, 10, '16,000', va='center', fontsize=SMALL, color=GREY)

F = json.load(open(DATA / 'forms.json')); a = at(299, 54, 146, 157)
a.plot([-.5, 4.5], [100] * 2, color=AXIS, lw=.44, zorder=1)
for x, (k, zh, en, hue) in enumerate(FORM):
    for s, dx in (('quiet', -.19), ('riichi', .19)):
        v, lo, hi = F[s][k]['rule on, share']
        a.bar(x+dx, v, .325, fc=rgba(hue,BAR[s]), ec=rgba(hue,.94), lw=.54, zorder=3)
        a.errorbar(x+dx, v, yerr=[[v-lo],[hi-v]], fmt='none', ecolor=rgba(LABEL[hue],.98),
                   elinewidth=.56, capsize=1.85, capthick=.52,zorder=5)
a.set(xlim=(-.5, 4.5), ylim=(0, 104), xticks=range(5), yticks=[0, 25, 50, 75, 100]); a.set_xticklabels([t(z_, e_) for _, z_, e_, *_ in FORM], linespacing=1.05); a.set_yticklabels(['0', '25', '50', '75', '100%']); a.tick_params(axis='x', length=0, pad=3); a.tick_params(axis='y', length=2, color=AXIS)
for p in ('left', 'bottom'): a.spines[p].set(color=AXIS, lw=.52)
a.text(-.405, 95.3, t('M-Deep', 'M-Deep'), va='center', color=GREY, fontsize=6.4)
tx(272, 132.5, t('追回 M-Deep 领先的比例', "Share of M-Deep's lead recovered"), rotation=90, ha='center', va='center')
one = 146 / 5
for u, v, s, c in ((0, 2, t('各项分开判断', 'Judged separately'), FORM[1][3]), (2, 5, t('合在一起判断', 'Judged together'), FORM[3][3])):
    f.add_artist(mpl.lines.Line2D([(299 + one * u + 4.2) / W, (299 + one * v - 4.2) / W], [31.5 / H] * 2, color=rgba(c, .85), lw=.49)); tx(299 + one * (u + v) / 2, 24, s, ha='center', va='center', color=LABEL[c], fontsize=6.5)
# Centre two short condition labels over b, with swatches matching both bar families.
for x0, alpha, name in ((t(327,322),BAR['quiet'],t('无明显威胁','No threat')),
                        (t(385,383),BAR['riichi'],t('有人立直','Riichi'))):
    for j,hue in enumerate((SAGE,LAVENDER)):
        f.add_artist(mpl.patches.Rectangle(((x0+5.2*j)/W,223.85/H),4.15/W,5.3/H,
                     fc=rgba(hue,alpha),ec=rgba(hue,.94),lw=.47))
    tx(x0+12.5,226.5,name,va='center',fontsize=6.7)
assert [round(F[s]['full']['rule on'][0]) for s in ('quiet', 'riichi')] == [62, 183]
for x0, s in ((4, 'a'), (265, 'b')): tx(x0, 227, s, weight='bold', fontsize=9.5, va='center')
save(f, 'partA')
