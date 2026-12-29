"""Factorial replay of the same C2 menus. Do not export raw records or identifiers."""
import sys, time, os, json, multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'v2'),str(HERE.parent)]
import human as h
from human import BASE,SP_EV_ROW,SP_MAX_EV_ROW,SP_REQ_START,SP_WIN_ROW,torch,HUMANS
NAMES=['target','attack_target','all_risks','full']
METRICS=['n',*NAMES,*['ron_diff_'+n for n in NAMES],
         'both','target_only','full_only','cross','tie_flip','max_shift_below_gap',
         'gap_sum','shift_sum','gap_sum_flip','shift_sum_flip',
         'gap_le10','flip_le10','gap_gt10_le100','flip_gt10_le100','gap_gt100','flip_gt100',
         'max_shift_sum','max_shift_flip_sum','same_base_flip']
@torch.inference_mode()
def score(batch,models,device,cal):
    x,m,p,_,rel,truth=batch
    xt=torch.as_tensor(x,device=device)
    pred=models[0].predict_probs(xt)
    ix=np.flatnonzero(pred['tenpai'].amax(1).cpu().numpy()>=.3)
    if not len(ix): return {}
    ref=pred['ron'].cpu().numpy()[ix]
    x,m,p,rel,truth=x[ix],m[ix],np.asarray(p)[ix],rel[ix],truth[ix]
    choices=m[:,:37]; row=np.arange(len(x))
    losses=h.estimate_opponent_losses(x,cal.get('base_loss',5200.))
    scale=cal['risk_scale']*np.asarray(cal['rank_multipliers'])[np.argmax(x[:,15:19,0],axis=1)]
    ev=x[:,SP_EV_ROW,BASE]*x[:,SP_MAX_EV_ROW,0,None]*100000.
    outs=x[:,SP_REQ_START:SP_REQ_START+34].sum(2)[:,BASE]
    attack=np.where((ev.max(1)>0)[:,None],ev,outs*cal.get('high_shanten_out_value',40.))
    attack=attack+1e-3*x[:,SP_WIN_ROW,BASE]+1e-5*(np.arange(37)<34)-1e-7*np.arange(37)
    risk=(ref*losses[:,:,None]).sum(1)
    generic=ref[row,rel]
    personal=np.empty_like(generic)
    for target in np.unique(p):
        J=np.flatnonzero(p==target)
        # Keep C2 batch shapes. Only load each specialist on batches including their own decisions.
        pred2=models[1+HUMANS.index(target)].predict_probs(xt[ix])['ron'].cpu().numpy()
        personal[J]=pred2[J,rel[J]]
    def menus(rb):
        # Preserve v2 accumulation order and the two reference tie-breaks exactly.
        r=(risk+(rb-generic)*losses[row,rel,None])[:,BASE]*scale[:,None]
        t=rb[:,BASE]*losses[row,rel,None]*scale[:,None]
        return [np.where(choices,z,-np.inf) for z in [-rb[:,BASE],attack-t,-r,attack-r]]
    q0,q1=menus(generic),menus(personal)
    a,b=[np.stack([q.argmax(1) for q in qq],axis=1) for qq in [q0,q1]]
    flip=(a!=b)
    ron=truth[row[:,None],BASE[a]].astype(int)-truth[row[:,None],BASE[b]].astype(int)
    # Best alternative under L1, and the largest reduction in any alternative's
    # risk relative to L1's chosen tile. Use all legal tiles, including third choices.
    src=a[:,3]
    eligible=choices.copy()
    eligible[row,src]=False
    gap=q0[3][row,src]-np.where(eligible,q0[3],-np.inf).max(1)
    u=(personal-generic)[:,BASE]*losses[row,rel,None]*scale[:,None]
    shift=np.where(eligible,u[row,src,None]-u,-np.inf)
    upper=shift.max(1)
    over=np.where(eligible,q1[3],-np.inf).max(1)-q1[3][row,src]
    strict=over>0
    full=flip[:,3]
    assert np.array_equal(strict,full&(over!=0))
    assert np.all(np.isfinite(gap)) and (gap>=0).all() and np.all(~full|(upper>=gap-1e-8))
    t=flip[:,0]
    intervals=(gap<=10,(gap>10)&(gap<=100),gap>100)
    rows=np.column_stack([np.ones(len(x)),flip,ron,t&full,t&~full,~t&full,
        strict,full&(over==0),upper<gap-1e-8,gap,np.abs(u[row,src]),gap*full,
        np.abs(u[row,src])*full,*[z for mask in intervals for z in (mask,mask&full)],
        upper,upper*full,full&(BASE[src]==BASE[b[:,3]])])
    assert rows.shape[1]==len(METRICS)
    return {k:rows[p==k].sum(0) for k in np.unique(p)}

def run():
    tic=time.monotonic()
    device='cuda:0'
    torch.set_num_threads(1)
    cal=h.read(h.FIX/'calib/reader_rank.json')
    models=[h.load_predictor(h.HUMAN_MODELS/f'{n}.pt',device)[0] for n in ['L1',*[f'L2_{p}' for p in HUMANS]]]
    output=HERE/'reader'
    output.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        for i,(old,jobs) in enumerate(h.replay_jobs('C2')):
            dest=output/(old.stem+'.npz')
            if dest.exists(): continue
            blocks=h.read(old)['game_blocks']
            assert len(jobs)==len(blocks)
            counts=np.zeros((len(jobs),len(HUMANS),len(METRICS)))
            for j,(job,game,oldblock) in enumerate(zip(jobs,pool.map(h.extract,jobs),blocks)):
                assert job[2]==oldblock['offset']
                bags=[];n=0
                def flush():
                    if not bags: return
                    for target,v in score(h.combine(bags,'C2'),models,device,cal).items():
                        counts[j,HUMANS.index(target)]+=v
                for packet in h.packets(game):
                    bags.append(packet);n+=len(packet[0])
                    if n>=160: flush();bags=[];n=0
                flush()
                orig=np.zeros((6,5))
                for (k,name),v in oldblock['rows']:
                    if name=='L1': orig[HUMANS.index(k)]=[v[0],v[1],v[4],v[2]-v[3],v[5]-v[6]]
                assert np.array_equal(counts[j][:,[0,1,4,5,8]],orig),(i,j,counts[j][:,[0,1,4,5,8]],orig)
            tmp=dest.with_suffix('.tmp')
            with tmp.open('wb') as f: np.savez_compressed(f,counts=counts,metrics=METRICS)
            os.replace(tmp,dest)
            print(i+1,len(jobs),int(counts[:,:,0].sum()),round(time.monotonic()-tic,1),flush=True)
    files=sorted(output.glob('*.npz'))
    total=np.concatenate([np.load(f)['counts'] for f in files])
    assert total.shape==(530,6,len(METRICS)) and total[:,:,0].sum()==62202
    np.savez_compressed(HERE/'reader.npz',counts=total,metrics=METRICS)
    print('done',time.monotonic()-tic)
if __name__=='__main__':run()
