"""Turn-conditional predictive information on existing A1 records. CPU only, no new play.
Run from the host after a1_reduce.py. All ratios use weighted sums, not averages of ratios.
"""
import json, time, csv
from pathlib import Path
import numpy as np
from a1_decisions import d,G,B,W,boot,add,LEVELS
from a1_reduce import A,sha,D,load,SRC

OUT=A/'information'
OUT.mkdir(exist_ok=True)
ORIG=D.parents[1]
PAY_SOURCE=ORIG/'human_only'
K=20
def write(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as out:
        wr=csv.DictWriter(out,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        wr.writeheader();wr.writerows(rows)

def validation():
    # Saved frozen features, and the three existing, early-stopped scalar heads. CPU.
    import torch
    from torch import nn
    torch.set_num_threads(1)
    pred=[];actual=[];turns=[];heads=[]
    idx=load(SRC)
    assert sha(SRC)==load(D/'config.json')['input_index_sha']
    for name in LEVELS:
        f=ORIG/'human_pay'/(name+'.pt')
        assert sha(f)==load(D/'config.json')['weights'][name][1]
        ck=torch.load(f,map_location='cpu',weights_only=True)
        m=nn.Sequential(nn.Linear(394,96),nn.SiLU(),nn.Linear(96,32),nn.SiLU(),nn.Linear(32,1),nn.Softplus())
        m.load_state_dict(ck['params']);heads.append(m.eval())
    games=set()
    with torch.no_grad():
        for file in sorted((PAY_SOURCE/'features').glob('valid-*.npz')):
            with np.load(file) as f,np.load(PAY_SOURCE/'labels'/file.name) as v:
                rows=f['row'];r=v['id']; y=v['pay']
                i,j,k=np.nonzero(y)
                np.testing.assert_array_equal(rows,np.column_stack((r[i,0],r[i,2],r[i,3],j,k)))
                np.testing.assert_array_equal(f['target'],y[i,j,k])
                games.update(r[:,0])
                turns.append(r[i,5]);actual.append(f['target'])
                pred.append(np.stack([m(torch.from_numpy(f[n])).flatten().numpy()*5200
                                      for n,m in zip(LEVELS,heads)],axis=1))
    assert len(games)==563 and all(idx[g]['split']=='valid' for g in games)
    assert len(set(games)&set(load(D/'config.json')['source_ids']))==0
    return np.concatenate(pred),np.concatenate(actual),np.concatenate(turns)

def band(t):
    return (t>6).astype(int)+(t>12).astype(int)
def dist_cost(cal,prices):
    pv,yv,tv=cal
    pt,yt,tt=prices
    # Predict the realized point category, with ties at the same point value left intact.
    values=np.union1d(yv,yt)
    a=np.searchsorted(values,yv);b=np.searchsorted(values,yt)
    C=len(values)
    def score(k,by_phase=True):
        cost=np.empty((len(yt),3))
        for l in range(3):
            edges=np.unique(np.quantile(pv[:,l],np.arange(1,k)/k))
            i=np.searchsorted(edges,pv[:,l]);j=np.searchsorted(edges,pt[:,l])
            freq=np.zeros((len(edges)+1,C))
            np.add.at(freq,(i,a),1)
            pooled=(freq+.5)/(freq.sum(1,keepdims=True)+C*.5)
            if by_phase:
                f=np.zeros((3,len(edges)+1,C))
                np.add.at(f,(band(tv),i,a),1)
                model=(f+100*pooled[None,:,:])/(f.sum(2,keepdims=True)+100)
                p=model[band(tt),j,b]
            else:p=pooled[j,b]
            cost[:,l]=-np.log2(p)
        return cost
    return b,score(K),[('ten_bins',score(10)),('forty_bins',score(40)),('pooled',score(20,False))],values

def sums(y,cost,t,g,k):
    # Per game, per draw count: sample size, empirical counts, sum of each log loss.
    z=np.zeros((21,G,k+4))
    cell=(t.astype('i8')*G+g)
    def agg(a):return np.bincount(cell,weights=a,minlength=21*G).reshape((21,G))
    z[:,:,0]=agg(None)
    if k==2:
        z[:,:,2]=agg(y)
        z[:,:,1]=z[:,:,0]-z[:,:,2]
    else:
        for col in range(k):z[:,:,col+1]=agg(y==col)
    for i in range(3):z[:,:,-3+i]=agg(cost[:,i])
    return z
def binary(y,p,t,g):
    z=np.zeros((21,G,6))
    for b in range(0,len(y),800000):
        part=slice(b,b+800000)
        prob=np.clip(p[part].astype('d'),1e-7,1-1e-7)
        cost=-np.log2(np.where(y[part,None],prob,1-prob))
        z+=sums(y[part],cost,t[part],g[part],2)
    return z

def summary(task,z,groups,save_contrasts=None):
    # Bootstrap recalculates per-turn no-information entropy in every resample.
    mat=boot(z.transpose(1,0,2).reshape(G,-1)).reshape(B+1,21,z.shape[2])
    n=mat[:,:,0]
    freq=mat[:,:,1:-3]
    bits=-(freq*np.log2(np.maximum(freq,1)/np.maximum(n[:,:,None],1))).sum(2)
    result=[];stats={}
    for key,ix in groups:
        sub=z[ix].sum(axis=0)
        N=n[:,ix].sum(1)
        if not N[0]:continue
        ok=np.where(N>0,N,np.nan)
        href=bits[:,ix].sum(1)/ok
        p0,pb,p1=(mat[:,ix,-3:].sum(axis=1)/ok[:,None]).T
        base=href-p0; bag=p0-pb; seq=pb-p1; both=p0-p1
        cost=dict(H=href,L0=p0,Lbag=pb,L1=p1,base=base,bag=bag,seq=seq,history=both,
                  full=href-p1,seq_minus_bag=seq-bag)
        if href[0]>0:
            for metric in ['base','bag','seq','history','full','L1']:
                cost['pct_'+metric]=100*cost[metric]/np.where(href>0,href,np.nan)
        rate=mat[:,ix,2].sum(1)/ok if z.shape[-1]==6 else None
        r=dict(task=task,period=key,games=int(sum(sub[:,0]>0)),n=int(N[0]),
               positives=int(sub[:,2].sum()) if rate is not None else int(N[0]))
        if rate is not None:add(r,'rate',rate)
        for kk,x in cost.items():add(r,kk,x)
        stats[key]=cost
        result.append(r)
    if save_contrasts is not None:
        for new,old in [('late','early'),('middle','early'),('late','middle')]:
            r=dict(task=task,period=new+' minus '+old)
            for k in stats[old]:add(r,k,stats[new][k]-stats[old][k])
            save_contrasts.append(r)
    return result

def run():
    verified=load(A/'verified.json')
    assert verified['config_sha']==sha(D/'config.json') and verified['manifest_sha']==sha(D/'sha256.json')
    assert sha(Path(__file__).with_name('a1_reduce.py'))==verified['sha_reduce']
    labels=[('early',list(range(1,7))),('middle',list(range(7,13))),('late',list(range(13,21))),
            ('all_draws',list(range(1,21))),('all_with_0',list(range(21)))]
    turns=[(f't{i:02d}',[i]) for i in range(18)]+[('t18+',list(range(18,21)))]
    bins=[(f'{k}-{k+2}',list(range(k,k+3))) for k in (1,4,7,10,13)]+[('16+',list(range(16,21)))]
    rows=[];diff=[];checks=[]
    ti=np.repeat(d.t,3); gi=np.repeat(d.game,3)
    tp=binary(d.ten.ravel(),d.tp.reshape(-1,3),ti,gi)
    rows+=summary('tenpai',tp,labels+turns+bins,diff)
    checks+=summary('no_riichi_tenpai',binary(d.ten[~d.ri],d.tp[~d.ri],ti[(~d.ri).ravel()],gi[(~d.ri).ravel()]),labels)
    print('readiness',time.ctime(),flush=True)
    t=ti.reshape(-1,3)[d.position].ravel()
    g=gi.reshape(-1,3)[d.position].ravel()
    for name,y,p in [('wait',d.wt,d.wp),('ron',d.payment>0,d.rp)]:
        z=binary(y.ravel(),p.reshape(-1,3),t,g)
        rows+=summary(name,z,labels+turns+bins,diff)
        print(name,time.ctime(),flush=True)
    keep=(~d.safe).ravel()
    checks+=summary('non_genbutsu_ron',binary((d.payment>0).ravel()[keep],d.rp.reshape(-1,3)[keep],t[keep],g[keep]),labels)
    valid=validation()
    assert len(valid[1])==77345
    mask=d.payment.ravel()>0
    prices=d.vp.reshape(-1,3)[mask],d.payment.ravel()[mask],t[mask]
    y,c,sens,vals=dist_cost(valid,prices)
    assert len(y)==141819
    def amount(task,cost,tags,dif=None):
        return summary(task,sums(y,cost,t[mask],g[mask],len(vals)),tags,dif)
    rows+=amount('payment',c,labels+turns+bins,diff)
    for key,cx in sens:checks+=amount(key,cx,labels+bins)
    # Also check whether the pattern depends on scoring granularity.
    alt=(valid[0],np.digitize(valid[1],[3900,7700,12000]),valid[2])
    alt_t=(prices[0],np.digitize(prices[1],[3900,7700,12000]),prices[2])
    yy,cc,coarse_checks,_=dist_cost(alt,alt_t)
    rows+=summary('four_payment_bands',sums(yy,cc,t[mask],g[mask],4),labels+turns+bins,diff)
    for nm,z in coarse_checks:
        checks+=summary('four_'+nm,sums(yy,z,t[mask],g[mask],4),labels)
    for name,cuts in [('flat_4k_8k_12k',[4000,8000,12000]),('big_7700',[7700]),('big_8000',[8000])]:
        scores,losses,_,_=dist_cost((valid[0],np.digitize(valid[1],cuts),valid[2]),
                                  (prices[0],np.digitize(prices[1],cuts),prices[2]))
        checks+=summary(name,sums(scores,losses,t[mask],g[mask],len(cuts)+1),labels)
    write('bits',rows);write('contrasts',diff);write('sensitivity',checks)
    print('amount values',vals.tolist(),len(rows),time.ctime(),flush=True)
    (OUT/'meta.json').write_text(json.dumps(dict(bootstrap=B,seed=20261222,original=verified['config_sha'],
        source=sha(Path(__file__)),count=G,amount_labels=vals.tolist(),valid_cases=len(valid[1]),test_cases=len(y),
        approx='Validation 20 equal-mass bins per predictor, additive 0.5 per amount; stage rates shrunk to pooled bin with mass 100. No 2026 frequencies in forecasts.',
        note='H is empirical label entropy given individual turn, not pooled stage. CE conditional on fixed predictions/calibration. Reported differences may be negative.'),indent=2))
if __name__=='__main__':run()
