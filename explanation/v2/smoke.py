"""GPU and Rust integration check; uses private test data outside scientific outputs."""
from collections import defaultdict
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch

from settings import FIX, HUMAN_MODELS, HUMANS, OUT, archive, read, write
from arena import Knob, ai_predictor, engine, game_arrays
from census import write_npz
from common import BASE, KAN_SELECT_ROW, load_libriichi
from human import a1, c2, packets
from predict import load_predictor
from replay_extract import extract


def run():
    torch.set_num_threads(1)
    device="cuda:0"
    if not torch.cuda.is_available():
        raise RuntimeError("No GPU exposed to the post-idle smoke test")
    models=[load_predictor(HUMAN_MODELS/f"{n}.pt",device)[0] for n in ["L1",*["L2_"+p for p in HUMANS]]]
    with tarfile.open(archive(2026),"r:") as tf:
        member=next(m for m in tf if m.isfile())
    sample=(2026,member.offset_data,member.size,["H01","","",""])
    batch=next(packets(extract(("A1",*sample))))
    x,m,*_=batch
    policy=engine("it240",device)
    a=defaultdict(lambda:np.zeros(8))
    a1(batch,policy,models[0],device,a)
    if sum(v[0] for v in a.values())!=len(x):raise ValueError("A1 sample accounting")
    base=policy.react_batch(x,m,None)[0]
    zero=Knob(policy,ai_predictor(device),0,device)
    if zero.react_batch(x,m,None)[0]!=base:raise ValueError("C3 zero knob mismatch")
    knob=Knob(policy,ai_predictor(device),1.,device)
    changed=knob.react_batch(x,m,None)[0]
    if not all(m[i,v] and (v==base[i] or (v<37 and base[i]<37 and not x[i,KAN_SELECT_ROW,0])) for i,v in enumerate(changed)):
        raise ValueError("C3 changed a non-discard or chose an illegal action")
    b=defaultdict(lambda:np.zeros(7))
    for pack in packets(extract(("C2",*sample))):
        c2(pack,models,device,b,read(FIX/"calib/reader_rank.json"))
        if len(b):break
    if not b or b[("H01","H01")][1] or b[("H01","H01")][4]:raise ValueError("C2 identity check")
    arena=load_libriichi().arena.Table(disable_progress_bar=True)
    random=engine("random",device);random.seed(78301)
    rotations = range(4)
    seats = [[0 if s==r else 1 for s in range(4)] for r in rotations]
    result = arena.play_with_stats([knob,random],seats,[(739410,805)]*4)
    with TemporaryDirectory() as tmp:
        file = Path(tmp) / "block.npz"
        write_npz(file, **game_arrays(result, 1, rotations))
        with np.load(file) as block:
            if not np.array_equal(block["ranks"][0], [list(row[1]) for row in result]) or not (block["hands"]>0).all():
                raise ValueError("Rust table result did not survive the block round trip")
    # Both reader configurations include pi0 for non-discard calls.
    for name in ["L1","sp_open","saint3","rl_v1","pi0","S42","Clone_Furo","Clone_Menzen"]:
        e=engine(name,device)
        a2=e.react_batch(x,m,None)[0]
        if not m[np.arange(len(m)),a2].all():raise ValueError(("illegal engine action",name))
    write(OUT/"jobs/smoke_result.json",dict(device=torch.cuda.get_device_name(0),games=len(result),
          zero_knob_identical=True,cross_player_diagonal_zero=True,rank_and_style_ok=True))


if __name__=="__main__":
    run()
