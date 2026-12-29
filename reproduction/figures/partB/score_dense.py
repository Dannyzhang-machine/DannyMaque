"""B 右下图的补评：各训练存档在同一批难分局面上，前两招的对数概率。只用 GPU 1。用法: CUDA_VISIBLE_DEVICES=1 python score_dense.py <L0|L0b> <存档目录>"""
import sys,io,time,numpy as np,torch,zstandard as zs
from pathlib import Path; from concurrent.futures import ThreadPoolExecutor
H=Path(__file__).resolve().parent; V9=Path.home()/'DannyMaque/training/v9_scoring_20261217'; sys.path.insert(0,str(V9))
from mjselfplay.engines import load_policy
l=sys.argv[1]; dev=torch.device('cuda'); M={'rl_v1':Path.home()/'DannyMaque/models/policy/rl_v1_20261019.pt'}
for f in sorted((H/sys.argv[2]).glob('*.pt')): M[f.stem]=f
for i in range(10,201,10):
    if i not in (50,100,150): M[f'{l}_{i:03d}']=V9/f'runs/v9/{l}/snapshots/it{i:05d}.pt'
assert all(Path(v).exists() for v in M.values()),[k for k,v in M.items() if not Path(v).exists()]
nets={k:load_policy(Path(v),dev) for k,v in M.items()}; fs=sorted((H/'obs').glob('c*.npz.zst')); print(len(nets),list(nets),len(fs),flush=True); assert len(fs)==35
def rd(f):
    with np.load(io.BytesIO(zs.ZstdDecompressor().decompress(f.read_bytes(),max_output_size=2**31))) as z: return {k:z[k] for k in z.files}
out=[]; t=time.time()
with ThreadPoolExecutor(3) as ex:
    fut=[ex.submit(rd,f) for f in fs[:3]]; nx=3
    for j in range(len(fs)):
        q=fut.pop(0).result()
        if nx<len(fs): fut.append(ex.submit(rd,fs[nx])); nx+=1
        n=len(q['obs']); L=np.zeros((len(nets),n,2),np.float32)
        with torch.inference_mode(), torch.autocast('cuda',dtype=torch.float16):
            for s in range(0,n,1200):
                e=s+1200; o=torch.from_numpy(q['obs'][s:e]).to(dev).float(); m=torch.from_numpy(q['mask'][s:e]).to(dev); k=torch.from_numpy(q['kan_select'][s:e]).to(dev); c=torch.from_numpy(q['cand'][s:e].astype(np.int64)).to(dev)
                for a,net in enumerate(nets.values()): L[a,s:e]=torch.log_softmax(net(o,m,k).float(),-1).gather(1,c).cpu().numpy()
        out.append(L); err=np.abs(np.exp(L[0])-q['top_p'][:,:2]).max(); print(j,n,round(time.time()-t,1),'rl_v1 err',err,flush=True); assert err<.03
np.savez(H/f'dense_{l}.npz',names=list(nets),L=np.concatenate(out,1),n=[o.shape[1] for o in out]); print('DONE',flush=True)
