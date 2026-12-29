import json,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import os; os.chdir(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':9,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9a9a96','xtick.color':'#666','ytick.color':'#666','axes.linewidth':.7})
import sys; sys.path.insert(0,'..'); import schedule as S
z=np.load('style.npz'); E=z['E']; D=100*z['deal']; C=z['C']; N=S.NAMES; ix={a:i for i,a in enumerate(N)}; se=np.load('elo.npz')['B'].std(0)
col={'L-3':'#b5541c','L-2':'#d98247','L-1':'#e3ae84','L0':'#77766f','L0b':'#aaa9a2','L+1':'#94b6d6','L+2':'#5088bd','L+3':'#245a8f'}
fig=plt.figure(figsize=(9.6,4.5)); gs=fig.add_gridspec(3,2,width_ratios=[1.75,1],wspace=.2,hspace=.35,left=.065,right=.985,top=.89,bottom=.115); ax=fig.add_subplot(gs[:,0])
p=ix['pi0']
off={'L-3':(-16,3),'L-2':(15,4),'L-1':(14,5),'L0':(-13,3),'L0b':(-19,-1),'L+1':(-6,9),'L+2':(-10,8),'L+3':(-4,-13)}
for l in S.LINES:
    I=[ix[f'{l}_{s:03d}'] for s in S.STEPS]; ax.plot([D[p],*D[I]],[E[p],*E[I]],color=col[l],lw=1.2,zorder=2,ls='--' if l=='L0b' else '-')
    ax.scatter(D[I],E[I],s=[12,20,30,52],color=col[l],edgecolor='w',lw=.8,zorder=3)
    ax.annotate(l.replace('-','−'),(D[I[3]],E[I[3]]),off[l],textcoords='offset points',ha='center',va='center',fontsize=9,color='#333')
O={'it240':(0,8),'rl_v1':(-1,9),'M-CQL':(24,3),'M-Deep':(-20,-7),'M-DQN':(-22,-3),'M-Unseen':(28,2)}
for o,d in O.items():
    i=ix[o]; ours=o in('it240','rl_v1'); ax.scatter(D[i],E[i],s=30,marker='D',color='#333' if ours else 'w',edgecolor='#333',lw=.9,zorder=4); ax.annotate(o,(D[i],E[i]),d,textcoords='offset points',ha='center',va='center',fontsize=7.5,color='#555')
ax.scatter(D[p],E[p],s=60,marker='*',color='#333',zorder=5); ax.annotate('起点 $\\pi_0$',(D[p],E[p]),(4,-12),textcoords='offset points',ha='center',fontsize=8.5,color='#333')
ax.errorbar(9.2,1505,yerr=se[ix['L0_200']],color='#777',lw=1,capsize=3); ax.text(9.35,1505,'一倍标准误',va='center',fontsize=7.5,color='#777')
ax.set_xlim(8.6,16.9); ax.set_ylim(1484,1513)
ax.set_xlabel('每局放铳率（%）   保守 ← → 激进'); ax.set_ylabel('Elo（起点 = 1500）'); ax.set_title('从同一起点散开，形成一座山',loc='left',fontsize=10.5)
ax.text(.995,.02,'点由小到大：第 50、100、150、200 轮',transform=ax.transAxes,ha='right',fontsize=7.5,color='#777')
th=[l for l in S.LINES if l!='L0b']; U=lambda l:np.array(json.load(open(f'../../../server_archives/20261222_v9/3090/configs/v9/{l}.json'))['utility'])
c=np.array([C[[ix[f'{l}_{s:03d}'] for s in S.STEPS]].mean(0) for l in th])
for k,(r,t) in enumerate((('L-3','只奖第一'),('L0','标准顺位'),('L+3','只罚第四'))):
    a=fig.add_subplot(gs[k,1]); v=100*c@U(r); a.axhline(0,color='#ddd',lw=.7,zorder=0); a.plot(range(7),v,color='#aaa',lw=1.1,zorder=1); b=v.argmax()
    a.scatter(range(7),v,s=26,color=[col[l] for l in th],edgecolor='w',lw=.7,zorder=2); a.scatter(b,v[b],s=95,facecolor='none',edgecolor='#333',lw=1,zorder=3)
    a.set_ylim(-11.5,6.5); a.set_yticks([-10,-5,0,5]); a.set_xticks(range(7),[l.replace('-','−') for l in th] if k==2 else []); a.text(.5 if k else .02,.08,'按“'+t+'”计分',transform=a.transAxes,ha='center' if k else 'left',fontsize=8.5,color='#444')
    if k==0: a.set_title('同一批比赛，换计分，山顶跟着移动',loc='left',fontsize=10.5)
    if k==1: a.set_ylabel('平均得分 ×100')
a.set_xlabel('训练线（四个时点平均），圈为最高')
fig.savefig('elo_map.png',dpi=170)
