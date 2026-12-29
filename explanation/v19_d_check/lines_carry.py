# 线内加密赛：训练途中的进步，换了同桌还在不在。焦点=新快照，按另外三家的风格分桌
import sys,numpy as np; from pathlib import Path; sys.path.insert(0,'explanation/v14_elo/lines'); import schedule as S, json
E=Path('explanation'); N=S.NAMES; ix={a:i for i,a in enumerate(N)}; ln=[x.rsplit('_',1)[0] if x[0]=='L' else x for x in N]; ag=np.array([l in('L-3','L-2','L-1') for l in ln]); co=np.array([l in('L+1','L+2','L+3') for l in ln]); ex=np.array([x.startswith('M-') for x in N]); un=np.array([x in('M-CQL','M-Unseen') for x in N])
def load(p):
    z=np.load(p); q=z['seats'][::4].astype(int); r=z['rank'].reshape(-1,4,4); return q,np.stack([np.stack([r[:,k,(m-k)%4] for k in range(4)],1) for m in range(4)],1)
qn,rn=load(E/'runs/d_elo_lines_20261224/games.npz'); qo,ro=load(E/'runs/d_elo_20261222/games.npz'); print('新赛场数',4*len(qn),'牌山',len(qn))
U={l:np.array(json.load(open(E.parent/f'server_archives/20261222_v9/3090/configs/v9/{l}.json'))['utility']) for l in S.LINES}
assert (qn[:,0]>=39).all(); foc=qn[:,0]; tri=qn[:,1:]; cn=(np.stack([(rn[:,0]==k).mean(1) for k in range(4)],1)); lean=ag[tri].sum(1)-co[tri].sum(1); step=np.array([int(N[f].rsplit('_',1)[1]) for f in foc]); line=np.array([ln[f] for f in foc])
p0=ix['pi0']; m,s=np.nonzero(qo==p0); cp=np.stack([(ro[m,s]==k).mean(1) for k in range(4)],1); to=np.array([np.delete(qo[a],b) for a,b in zip(m,s)]); lp=ag[to].sum(1)-co[to].sum(1)
R=np.arange(4.); bk={'另三家偏激进':(lambda t,l:l>=1),'大致平衡':(lambda t,l:l==0),'另三家偏保守':(lambda t,l:l<=-1),'很偏激进≥2':(lambda t,l:l>=2),'很偏保守≤−2':(lambda t,l:l<=-2),'有未见过的外部模型':(lambda t,l:un[t].any(1)),'没有外部模型':(lambda t,l:~ex[t].any(1))}
def ms(x): return x.mean(),x.std()/len(x)**.5
for l in S.LINES:
    print('\n'+l,'16 个新快照合并（各步等量），对 π0 的进步。左：自己计分×100，右：平均名次（正为好）')
    for nm,f in bk.items():
        a=(line==l)&f(tri,lean); b=f(to,lp); u=ms(cn[a]@U[l]*100); v=ms(cp[b]@U[l]*100); r=ms(-(cn[a]@R)); t=ms(-(cp[b]@R)); print(f"  {nm:12s} n={a.sum():6d}  自己计分 {u[0]-v[0]:+.2f}±{(u[1]**2+v[1]**2)**.5:.2f}   名次 {r[0]-t[0]:+.4f}±{(r[1]**2+t[1]**2)**.5:.4f}")
print('\n独立复查：激进线与保守线新快照之差（名次，正=激进好）')
for nm,f in bk.items():
    a=ms(-(cn[(line=='L-3')&f(tri,lean)]@R)); b=ms(-(cn[(line=='L+3')&f(tri,lean)]@R)); c=ms(-(cn[(line=='L0')&f(tri,lean)]@R)); g=lambda x,y:f"{x[0]-y[0]:+.4f}±{(x[1]**2+y[1]**2)**.5:.4f}"; print(f'  {nm:12s} L-3 比 L+3 {g(a,b)}  L0 比 L-3 {g(c,a)}  L0 比 L+3 {g(c,b)}')
print('\n前半程(10–90)与后半程(110–190)的进步，自己计分×100：')
for l in S.LINES:
    for nm in ('另三家偏激进','另三家偏保守'):
        f=bk[nm]; b=ms(cp[f(to,lp)]@U[l]*100); o=[]
        for w in (step<100,step>100): a=ms(cn[(line==l)&f(tri,lean)&w]@U[l]*100); o.append(f'{a[0]-b[0]:+.2f}±{(a[1]**2+b[1]**2)**.5:.2f}')
        print(' ',l,nm,o)
