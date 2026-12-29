"""Plotting data for A1. All coordinates computed before reading discard history.
All three actions in each policy family are unrestricted. Holdout decisions only."""
from hand_paths import D,load,sha,np,json
from value_inputs import read
from pathlib import Path
P=D/'river_audit';out=P/'reading_map';out.mkdir(exist_ok=True)
def main():
    assert sha(P/'paired.npz')==load(P/'review.json')['paired_sha']
    q=np.load(P/'paired.npz')
    d=read()
    n=len(d.g);i=np.arange(n)
    assert n==437899 and (q['id'][:,7]==d.t).all()
    x=q['results'];leg=d.legal
    tiers=d.order[i[:,None],np.stack([i*0,d.bag,d.move],1)]
    assert np.array_equal(tiers,x[:,0,:,7])
    ev=d.ev; r=d.R0
    # Deterministic tie order: value, win, action ID.
    attack=np.lexsort((d.order,-d.win,-np.where(leg,ev,-np.inf)),axis=1)[:,0]
    safest=np.lexsort((d.order,-d.win,-ev,np.where(leg,r,np.inf)),axis=1)[:,0]
    # Best two under coarse forecast, labelled by higher and lower attacking value.
    h=(ev[:,0]<ev[:,1]).astype(int)
    tie=(ev[:,0]==ev[:,1])
    h[tie]=(r[tie,0]<r[tie,1]).astype(int)
    weaker=1-h
    # Alternative on the upper envelope closest to displacing attack (weight sweep).
    delt=ev[i,attack,None]-ev;avoid=r[i,attack,None]-r
    ratio=delt/np.where(leg&(avoid>0),avoid,1)
    ratio[~leg|(avoid<=0)]=np.inf
    first=np.lexsort((d.order,-avoid,ratio),axis=1)[:,0]
    first[~np.isfinite(ratio.min(1))]=attack[~np.isfinite(ratio.min(1))]
    results=dict(g=d.g,sel=d.sel,t=d.t,ri=d.ri,sh=d.sh,best=ev[i,attack],risk=r[i,attack],safest=r[i,safest],
                 meanr=(r*leg).sum(1)/leg.sum(1),gap=d.gap[:,1],
                 avgpair=(r[:,0]+r[:,1])/2,truth=d.actual[i,attack],num=leg.sum(1))
    for name,b,c in [('extreme',attack,safest),('closest',h,weaker),('threshold',attack,first)]:
        results[name+'_x']=ev[i,b]-ev[i,c]
        results[name+'_y']=r[i,b]-r[i,c]
        results[name+'_identical']=b==c
        results[name+'_same']=(ev[i,b]==ev[i,c])
        assert np.all(results[name+'_x']>=0)
    for k,mode in enumerate(['fixed','matched','safe']):
        loss=x[:,k,:,0];cost=x[:,k,:,2];ch=x[:,k,:,7].astype(int)
        for j in range(3):
            results[f'{mode}_cost{j}']=cost[:,j]-cost[:,0]
            results[f'{mode}_loss{j}']=loss[:,j]-loss[:,0]
            results[f'{mode}_change{j}']=ch[:,j]!=ch[:,0]
            results[f'{mode}_push{j}']=ch[:,j]==d.order[i,attack]
            results[f'{mode}_pure{j}']=(ev[i,attack]==ev[i,(d.order==ch[:,j,None]).argmax(1)])
        assert np.isfinite(cost).all() and np.isfinite(loss).all()
    cfg=dict(script=sha(Path(__file__)),audit=sha(P/'paired.npz'),n=n)
    # Per-decision summaries for reconstruction checks on the server.
    np.savez_compressed(out/'all.npz',**results)
    (out/'source.json').write_text(json.dumps(cfg))
    for name in ['extreme','closest','threshold']:
        a=results[name+'_x'];b=results[name+'_y']
        print(name,'same',sum(results[name+'_identical']),'ties',sum(a==0),'b<0',sum(b<0))
        for m in [b>a,a>=b,a==0,(a>0)&(b>0)]:
            print('n',m.sum(),'mean',*[np.round(-(results[mode+'_loss2']+results[mode+'_cost2'])[m].mean(),2) for mode in ['fixed','matched']])
        print(np.round(np.quantile(np.c_[a,b],[.01,.2,.5,.8,.9,.95,.99],axis=0),1))
if __name__=='__main__':main()
