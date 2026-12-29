"""Small companion plot. Uses the archived summaries only."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

here=Path(__file__).resolve().parent
faces={f.name for f in font_manager.fontManager.ttflist}
face=next(f for f in ['Microsoft YaHei','Noto Sans CJK SC','Noto Sans CJK JP','SimHei','PingFang SC'] if f in faces)
plt.rcParams.update({'font.family':face,'axes.unicode_minus':False,'font.size':11})
s=json.loads((here/'sensitivity.json').read_text())
fresh=json.loads((here/'fresh.json').read_text())
dark='#172E43'
teal='#00796C'
muted='#496177'
ochre='#A05A15'
grey='#98AAB9'
fig=plt.figure(figsize=(12.8,5.3),facecolor='white')
fig.text(.04,.926,'换一组对手，策略的强弱顺序还成立吗？',fontsize=20,color=dark,weight='bold')
fig.text(.04,.853,'横轴为平均顺位改善量，正值代表前者占优。实心点是估计值，横线是逐项 95% 区间。',fontsize=11.5,color=muted)
fig.add_artist(plt.Line2D([.04,.96],[.804,.804],color='#D2DEE6',lw=1))
def chart(x,y,width,lim,ticks):
    ax=fig.add_axes([x,y,width,.405])
    ax.set_xlim(*lim)
    ax.set_ylim(-.7,2.7)
    for k in ax.spines.values(): k.set_visible(False)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda z,_:'0' if abs(z)<1.e-6 else f'{z:+.2f}'))
    ax.tick_params(axis='both',length=0,pad=8,colors=muted,labelsize=10)
    ax.set_yticks([])
    ax.grid(axis='x',color='#E6EEF2',zorder=-2)
    ax.axvline(0,color='#536C80',lw=1.1,zorder=1)
    return ax
def point(ax,i,mu,ci,c):
    ax.plot(ci,[i,i],lw=2,color=c,solid_capstyle='round',zorder=3)
    ax.scatter(mu,i,72,facecolor=c,edgecolor='white',linewidth=1.3,zorder=4)
    ax.annotate(f'{mu:+.4f}',(mu,i),xytext=(0,9),textcoords='offset points',fontsize=11,color=c,ha='center')
fig.text(.04,.718,'旧数据   高评分策略相对低评分策略',fontsize=14,weight='bold',color=dark)
fig.text(.04,.65,'按评分差对半分组，每对策略等权。',fontsize=10.8,color=muted)
a=chart(.155,.185,.305,(-.026,.056),np.arange(-.02,.051,.02))
for j,(key,name) in enumerate([('large_gap','评分差较大'),('small_gap','评分差较小'),('all_pairs','全部')]):
    v=s['ordered_67'][key]
    stat=v['contrast']
    a.text(-.029,2-j,f"{name}  {v['pairs']} 对",horizontalalignment='right',verticalalignment='center',color=dark,fontsize=11)
    point(a,2-j,stat['mean'],stat['ci95'],teal)
fig.text(.04,.048,'同席替换，对手与相对座次相同。用后 300 个牌山评估。',color=muted,fontsize=10)
fig.text(.524,.718,'独立复测   副露型策略相对 M-DQN',fontsize=14,weight='bold',color=dark)
fig.text(.524,.65,'空心点是旧数据中筛出的结果，未控制对手的相对座次。',fontsize=10.8,color=muted)
b=chart(.625,.185,.33,(-.096,.096),np.arange(-.08,.081,.04))
for j,(key,name) in enumerate([('first','阵容 A'),('second','阵容 B')]):
    f=fresh[key]
    y=1.95-j*1.65
    b.text(-.104,y-.14,name,ha='right',va='center',color=dark,fontsize=11)
    point(b,y,f['gain'],f['ci95'],ochre)
    old=s['old_screen'][j]['means'][2]
    b.scatter(old,y-.39,s=58,facecolor='white',edgecolor=grey,linewidth=1.8,zorder=4)
    b.annotate(f'{old:+.4f}',(old,y-.39),xytext=(0,-17),textcoords='offset points',fontsize=10,color=muted,ha='center')
fig.text(.524,.048,'新牌山 600 个，覆盖全部对手座次。两组共 9,600 场半庄。',color=muted,fontsize=10)
fig.savefig(here/'order.png',dpi=145)
