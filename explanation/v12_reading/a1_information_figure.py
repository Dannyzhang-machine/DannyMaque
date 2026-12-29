"""One aligned display for the A1 turn-by-turn summaries. No interpolation of missing cases."""
from pathlib import Path
import csv, subprocess
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fonts
from matplotlib.lines import Line2D
from fontTools.ttLib import TTFont
from a1_information import OUT
mpl.rcParams.update({'font.size':9,'svg.fonttype':'path','pdf.fonttype':42,'axes.unicode_minus':True,
                      'lines.solid_capstyle':'round','lines.solid_joinstyle':'round','axes.linewidth':0,
                      'figure.facecolor':'white','savefig.facecolor':'white','text.color':'#243b49'})
with (OUT/'bits.csv').open(encoding='utf-8-sig') as f: data={(r['task'],r['period']):r for r in csv.DictReader(f)}
def font(w):
    f=OUT/('font-'+w+'.otf')
    if not f.exists():
        path=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-'+w+'.ttc')
        face=TTFont(path,fontNumber=2)
        face.save(f)
    return f
reg,bold=map(font,('Regular','Bold'))
ink='#1e3443'; muted='#4c6778'; grid='#dfe8ec'; faint='#a8b8c1'
blue='#246896'; orange='#ab571f'; sea='#498bbc'; sand='#d58a4c'
def draw(zh):
    W,H=850,564
    F=plt.figure(figsize=(W/72,H/72),dpi=160)
    def t(c,e):return c if zh else e
    def label(x,y,s,size=9,col=ink,strong=False,align='left',**kw):
        return F.text(x/W,1-y/H,s,ha=align,va='center',color=col,
             fontproperties=fonts.FontProperties(fname=(bold if strong else reg),size=size)
             if not kw.pop('num',False) and zh else fonts.FontProperties(family='DejaVu Sans',weight='bold' if strong else 'regular',size=size),**kw)
    def line(x,y,x2,y2,c=grid,lw=.65,**kw):
        F.add_artist(Line2D([x/W,x2/W],[1-y/H,1-y2/H],lw=lw,color=c,transform=F.transFigure,**kw))
    left=117;right=450; width=right-left
    label(17,20,t('牌河里，哪些信息在什么时候有用？','What does the discard history reveal as play progresses?'),15.7,ink,True)
    label(830,21,t('天凤   /   1,030 场半庄','Tenhou   /   1,030 matches'),9,muted,False,'right')
    label(17,45,t('以只知道当前巡目为起点。每增加一层信息，预测误差减少多少？','Reductions in predictive log loss relative to knowing the turn alone.'),10,muted)
    line(17,61,833,61,ink,.8)
    label(17,81,t('预测目标','Target'),9.4,ink,True)
    for xx,c,txt,ls in [(left,orange,t('谁打过哪些牌','Discard ownership'),'--'),(left+138,blue,t('顺序、时机与手切摸切','Order, timing and draw status'),'-')]:
        line(xx,81,xx+17,81,c,1.7,ls=ls)
        label(xx+23,81,txt,9.0,c,True)
    label(right,81,t('增量（%）','Gain (%)'),8.1,muted,False,'right')
    line(466,71,466,499)
    label(485,81,t('阶段','Turns'),8.8,muted,True)
    label(559,81,t('基准 → 剩余（比特）','Prior → left (bits)'),8.6,muted,True,'center')
    for xx,s,c in [(660,t('桌况','State'),ink),(722,t('+ 归属','+ Who'),orange),(786,t('+ 时序','+ When'),blue)]:
        label(xx,81,s,9,c,True,'center')
    line(17,96,833,96)
    tasklist=['tenpai','wait','ron','four_payment_bands']
    tasks=[t('听牌','Tenpai'),t('待牌','Wait'),t('放铳风险','Deal-in'),t('打点档位','Hand value')]
    captions=[t('对手听牌了吗','Ready to win?'),t('这张牌能成和形吗','Completes hand?'),t('能荣和这张牌吗','Legal win?'),t('能荣和时的大小','If a win is legal')]
    keys=['1-3']+[f't{i:02d}' for i in range(4,18)]+['t18+']
    periods=['early','middle','late']
    plabel=[t('早','1–6'),t('中','7–12'),t('晚','13+')]
    x=np.array([2]+list(range(4,19)))
    xlim=(1.8,18.3)
    def xx(v):return left+width*(v-xlim[0])/(xlim[1]-xlim[0])
    for j,task in enumerate(tasklist):
        y=96+j*100
        label(17,y+40,tasks[j],12 if zh else 10,ink,True)
        label(17,y+60,captions[j],8.3 if zh else 7.9,muted)
        # Read uncertainty and its decomposition in the same row as the trajectory.
        for r,period in enumerate(periods):
            dat=data[task,period]; cy=y+24+r*26
            label(493,cy,plabel[r],8.7,muted,False,'center')
            label(550,cy,f"{float(dat['H']):.3f}",8.7,muted,False,'right',num=True)
            label(562,cy,'→',9.6,faint,False,'center',num=True)
            label(574,cy,f"{float(dat['L1']):.3f}",8.7,ink,False,'left',num=True)
            for cx,measure,c in [(660,'base',ink),(722,'bag',orange),(786,'seq',blue)]:
                v=float(dat['pct_'+measure])
                fmt=f'{v:.1f}'.replace('-','−')
                if fmt=='−0.0':fmt='0.0'
                if measure=='base':fmt+='%'
                label(cx,cy,fmt,9.2,c,measure!='base' and v>=max(float(dat['pct_bag']),float(dat['pct_seq'])), 'center',num=True)
        if j<3:line(17,y+100,833,y+100)
        ax=F.add_axes([left/W,1-(y+90)/H,width/W,80/H])
        limits,yticks=[((-1.,17.3),[0,5,10,15]),((-.9,5.),[0,2,4]),((-1.,5.),[0,2,4]),((-3.4,7.3),[0,3,6])][j]
        ax.set(xlim=xlim,ylim=limits,xticks=[],yticks=yticks)
        ax.tick_params(length=0,labelsize=7.8,colors=muted,pad=4)
        for v in yticks:ax.axhline(v,color='#afc1c9' if v==0 else grid,lw=.62,zorder=0)
        for v in (6.5,12.5):ax.axvline(v,color='#b7c6cf',lw=.58,ls=(0,(2,2)),zorder=0)
        for key,c,edge,ls in [('pct_bag',orange,sand,(0,(3,1.8))),('pct_seq',blue,sea,'solid')]:
            def vec(col):return np.array([float(data[task,k][key+col]) for k in keys])
            ax.fill_between(x,vec('_lo'),vec('_hi'),color=edge,alpha=.19,lw=0)
            ax.plot(x,vec(''),color=c,lw=1.65,ls=ls)
            ax.scatter([x[-1]],[vec('')[-1]],color=c,s=8,linewidths=0,zorder=3)
        if j==0:
            ax.annotate(t('约第 10 巡','Around turn 10'),xy=(9.65,1.9),xytext=(8.8,9.0),
                 arrowprops=dict(arrowstyle='-',lw=.75,shrinkA=2,shrinkB=3,color=muted),
                 fontproperties=fonts.FontProperties(fname=reg,size=8.3),ha='right',color=muted)
    for a0,txt in [(2,'1–3'),(4,'4'),(6,'6'),(8,'8'),(10,'10'),(12,'12'),(14,'14'),(16,'16'),(18,'18+')]:
        label(xx(a0),502,txt,8.3,muted,False,'center',num=True)
    label(93,502,t('巡目','Turn'),8.5,muted,False,'right')
    line(17,516,833,516,ink,.65)
    label(17,531,t('早巡 1–6  ·  中巡 7–12  ·  晚巡 13 及以后。阴影为逐点 95% 区间。各项增量均以同巡目基准为分母，负值表示该步预测变差。','Shading shows pointwise 95% intervals. Gains are percentages of the turn-only baseline. A negative gain means higher log loss.'),8.55,muted)
    label(17,547,t('待牌和荣和按每家对手、每张候选牌判断。打点仅限可荣和，按 3,900、7,700、12,000 点分为四档，由独立验证集换算概率。','Wait and deal-in are per opponent and discard. Hand value uses four bands split at 3,900, 7,700 and 12,000 points, calibrated on validation games.'),8.55,muted)
    F.canvas.draw()
    for item in F.texts:
        bb=item.get_window_extent(F.canvas.get_renderer())
        assert bb.x0>=0 and bb.x1<=F.bbox.width and bb.y0>=0 and bb.y1<=F.bbox.height,item.get_text()
    for ext in ['png','svg']:
        F.savefig(OUT/(('information_zh' if zh else 'information')+'.'+ext),dpi=175)
    plt.close(F)
if __name__=='__main__':
    draw(True)
    draw(False)
