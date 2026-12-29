"""Preview the two terms of the change in the score for the chosen discard."""
from a1_reduce import A
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager
import subprocess
fontfile=subprocess.check_output(['fc-match','-f','%{file}','Noto Sans CJK SC']).decode()
font_manager.fontManager.addfont(fontfile)
family=font_manager.FontProperties(fname=fontfile).get_name()
mpl.rcParams.update({'font.family':family,'axes.spines.right':False,'axes.spines.top':False,
                     'axes.spines.left':False,'axes.spines.bottom':False,'axes.unicode_minus':False,
                     'font.size':10,'svg.fonttype':'path','axes.edgecolor':'#abbac1'})
rows=list(csv.DictReader((A/'turn_bins.csv').open(encoding='utf-8-sig')))
x=np.arange(len(rows))
def vec(k):return np.array([float(r[k]) for r in rows])
fig=plt.figure(figsize=(8.45,4.75),facecolor='white')
ax=fig.add_axes([.075,.174,.891,.67])
ink='#223740';mut='#516873'
fig.text(.032,.921,'从基础桌况到完整弃牌历史，选牌的取舍怎样变化？',color=ink,weight='bold',size=14)
fig.text(.034,.857,r'$L_1$ 相对 $L_0$ 的平均变化（点 / 决策）    ·    仅含有点数估值的局面    ·    阴影为 95% 置信区间',size=9.2,color=mut)
ax.set(xlim=(-.12,9.35),ylim=(-4,78))
ax.tick_params(length=0,pad=6,colors=mut,labelsize=9)
ax.set_xticks(x,[r['turns'].replace('-','–') for r in rows])
ax.set_yticks(np.arange(0,71,20))
for t in ax.get_yticks():ax.axhline(t,color='#adbfc9' if t==0 else '#e5edf0',lw=.8,zorder=-1)
for key,col,shade,label,shape in [('saved','#276790','#d6e9f5','少承担的潜在赔付','o'),
                                  ('cost','#a5552b','#f8dcc8','放弃的进攻估值','s')]:
    y=vec(key)
    ax.fill_between(x,vec(key+'_lo'),vec(key+'_hi'),facecolor=shade,alpha=.82,edgecolor='none')
    ax.plot(x,y,lw=1.6,marker=shape,ms=4,mec='white',mew=.6,color=col)
    ax.text(x[-1]+.18,y[-1]+2.7,label,va='center',color=col,fontsize=9.8)
    ax.text(x[-1]+.18,y[-1]-3.3,f'{y[-1]:.1f} 点',va='center',color=col,fontsize=10.2,weight='bold')
ax.text(8.85,-9,'巡目',ha='center',va='center',fontsize=9,color=mut)
fig.text(.034,.045,'2026 年天凤留出牌谱  ·  1,030 场半庄  ·  第 15 巡及以后合并  ·  衡量当下选牌，不含后续对局收益',size=8.7,color=mut)
for ext in ['png','svg']:fig.savefig(A/('turn_tradeoff.'+ext),dpi=178)
