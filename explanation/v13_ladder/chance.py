"""How often each form takes M-Deep's tile, against the share of the lead it recovers.  python chance.py

Exploratory, written after the main results. Reads finished runs only, CPU, about 30 s.
"""
import sys, os, json, io, contextlib
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent)); sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np, torch
torch.set_num_threads(4)
with contextlib.redirect_stdout(io.StringIO()):
    from swaps import lead,w,wall,W,B,quiet,c,black,rule
from forms import Form,FORMS,DST,COLS,join
print('inputs',len(COLS)+8,'COLS',len(COLS))
z=[np.load(DST/f'fork_{b:04d}.npz') for b in range(96)]
x,g,tile,k=[np.concatenate([a[n] for a in z]) for n in('x','legal','tile','ctx')]
at=[((tile==v[:,None])&g).argmax(1) for v in(black,rule)]; i=np.arange(len(x))
ri=c('riichi')>0; G=dict(all=ri|True,quiet=quiet,riichi=ri,other=~ri&~quiet)
P={}
u=torch.as_tensor(join(x,k)); v=torch.as_tensor(g)
two=torch.stack([u[i,at[0]],u[i,at[1]]],1); ok=torch.ones(len(x),2,dtype=bool)
for f in FORMS:
    r=[]
    for s in range(3):
        if f=='sum': y=x[:,:,COLS].astype('d')@np.load(DST/'sum_w.npy'); r.append(y[i,at[0]]>y[i,at[1]]); continue
        n=Form(f,u.shape[2]); n.load_state_dict(torch.load(DST/f'{f}_{s}.pt',weights_only=True,map_location='cpu')); n.eval()
        with torch.inference_mode():
            if f=='table': y=torch.cat([n(u[a:a+2048],v[a:a+2048]) for a in range(0,len(u),2048)]).numpy(); r.append(y[i,at[0]]>y[i,at[1]])
            else: y=torch.cat([n(two[a:a+2048],ok[a:a+2048]) for a in range(0,len(u),2048)]).numpy(); r.append(y[:,0]>y[:,1])
    P[f]=np.mean(r,0)
bc=lambda a:np.bincount(wall,a,W)
ci=lambda q:np.round(np.percentile(q,[2.5,97.5]),1).tolist()
T=bc(w*lead[:,1])
for m,q in G.items():
    d=bc(w*q); L=bc(w*q*lead[:,1])
    print('==',m,'share of disagreements %.1f'%(100*d.sum()/bc(w).sum()),'lead %.1f'%(L.sum()/d.sum()),'share of total lead %.1f'%(100*L.sum()/T.sum()),ci(100*(B@L)/(B@T)))
    for f in FORMS:
        a=bc(w*q*P[f]); b=bc(w*q*lead[:,1]*P[f])
        pr=100*a.sum()/d.sum(); sh=100*b.sum()/L.sum(); boot=100*(B@b)/(B@L)-100*(B@a)/(B@d)
        # mean lead where the form takes M-Deep's tile, and where it keeps the rule's
        t=b.sum()/a.sum(); o=(L-b).sum()/(d-a).sum(); bt=(B@b)/(B@a)-(B@(L-b))/(B@(d-a))
        print('  %-7s takes %.1f%% recovers %.1f%% diff %.1f'%(f,pr,sh,sh-pr),ci(boot),'| lead where taken %.0f, where not %.0f, gap'%(t,o),ci(bt))
