"""A2 reliability on the existing held-out human and AI reader datasets."""
import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
import torch

from settings import AI, AI_MODEL, HERE, HUMAN_MODELS, OUT, read, write
from census import write_npz
from predict import load_predictor

TASKS = ("ron","tenpai")


def records(path):
    with np.load(path) as d:
        return d["obs"],d["legal"].astype(bool),d["ron"],d["tenpai"]


@torch.inference_mode()
def collect(kind,device):
    folder = (HERE/"inputs/human_data") if kind=="human" else AI/"ai_data"
    model_path = HUMAN_MODELS/"L1.pt" if kind=="human" else AI_MODEL
    model = load_predictor(model_path,device)[0]
    index = read(folder/"index.json")
    out = OUT/"A2"/kind
    by_split = {}
    for split in ("valid","test"):
        rows = [r for r in index if r["split"]==split and not
                (kind=="ai" and split=="valid" and "S42" in r["seats"])]
        if not rows:
            raise ValueError(f"No {kind} {split} games")
        sub = out/split
        for start in range(0,len(rows),16):
            dest = sub/f"{start:05d}.npz"
            if dest.is_file():
                continue
            items = {key:[] for key in ("ron_x","ron_y","tenpai_x","tenpai_y")}
            decisions = 0
            with ThreadPoolExecutor(max_workers=2) as pool:
                for obs,legal,ron,tenpai in pool.map(records,[folder/r["file"] for r in rows[start:start+16]]):
                    decisions += len(obs)
                    for j in range(0,len(obs),192):
                        sl = slice(j,j+192)
                        logits = model(torch.as_tensor(obs[sl],dtype=torch.float32,device=device))
                        m = np.broadcast_to(legal[sl,None,:],ron[sl].shape)
                        items["ron_x"].append(logits["ron"].cpu().numpy()[m])
                        items["ron_y"].append(ron[sl][m])
                        items["tenpai_x"].append(logits["tenpai"].cpu().numpy().ravel())
                        items["tenpai_y"].append(tenpai[sl].ravel())
            write_npz(dest,decisions=np.int64(decisions),**{k:np.concatenate(v) for k,v in items.items()})
        by_split[split] = dict(games=len(rows),blocks=len(set(r["block"] for r in rows)),
                               files=[sub/f"{j:05d}.npz" for j in range(0,len(rows),16)])
    return by_split


def load_pairs(files,task):
    xs,ys=[],[]
    for file in files:
        with np.load(file) as d:
            xs.append(d[task+"_x"]); ys.append(d[task+"_y"])
    return np.concatenate(xs),np.concatenate(ys).astype(bool)


def reliability(x,y,temp):
    idx = np.argsort(x,kind="stable")
    p = expit(x[idx]/temp)
    y = y[idx]
    bins = []
    for group in np.array_split(np.arange(len(p)),15):
        if len(group):
            bins.append(dict(n=len(group),predicted=float(p[group].mean(dtype=np.float64)),
                             observed=float(y[group].mean())))
    return dict(n=len(x),ece=sum(b["n"]*abs(b["predicted"]-b["observed"]) for b in bins)/len(x),bins=bins)


def run(kind,device):
    import matplotlib.pyplot as plt
    torch.set_num_threads(1)
    out = OUT/"A2"/kind
    splits=collect(kind,device)
    summary={s:{k:v for k,v in z.items() if k!="files"} for s,z in splits.items()}
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,task in zip(axes,TASKS):
        x,y=load_pairs(splits["valid"]["files"],task)
        def loss(log_t):
            z=x/np.exp(log_t)
            return float((np.logaddexp(0.,z)-y*z).mean(dtype=np.float64))
        opt=minimize_scalar(loss,bounds=(-4.,4.),method="bounded")
        if not opt.success:
            raise ValueError("Temperature fit failed")
        temp=float(np.exp(opt.x))
        x,y=load_pairs(splits["test"]["files"],task)
        before,after=reliability(x,y,1.),reliability(x,y,temp)
        summary[task]=dict(temperature=temp,raw=before,calibrated=after)
        end=0
        for name,result in [("raw",before),("temperature-scaled",after)]:
            p=[b["predicted"] for b in result["bins"]]; obs=[b["observed"] for b in result["bins"]]
            ax.plot(p,obs,"o-",markersize=3,label=f"{name} (ECE {result['ece']:.3f})")
            end=max(end,max(p),max(obs))
        ax.plot([0,end],[0,end],color=".55",linestyle="--")
        ax.set(xlabel="Predicted probability",ylabel="Observed frequency",title=task)
        ax.legend(fontsize=8)
    fig.suptitle(f"{kind.capitalize()} held-out games")
    fig.tight_layout();fig.savefig(out/"calibration.png",dpi=160);plt.close(fig)
    write(out/"summary.json",summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("kind",choices=["human","ai"])
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    run(args.kind,args.device)
