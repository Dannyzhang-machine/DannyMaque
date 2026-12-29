"""Compare shape and cardinal errors on the manuscript's complete dice grid."""
from spin_geometry import *
import sys
if (HOME.parents[1]/'paper/analysis/doubling.py').is_file():sys.path.insert(0,str(HOME.parents[1]/'paper/analysis'))
import doubling as game

def mask(k):
    # One representative for every retained behavior, including the capped offer threshold.
    a=game.GRID
    return (a[:,1]>k)|((a[:,1]==k)&(a[:,3]==0)) if k>=5 else np.ones(len(a),bool)

def stats(f):
    z=decompose(f)
    return {k:z[k] for k in ['n','rms','payoff_rms','fraction','cycle_rate','fraction_cycle','fraction_transitive','fraction_tied']}
def run():
    original,codes=game.exact(game.GRID,2)
    limited,unique=game.exact(game.GRID,8)
    keep=mask(8)
    assert keep.sum()==756
    np.testing.assert_array_equal(np.unique(unique[keep],axis=0),np.unique(unique,axis=0))
    out={}
    for key,selector in [('grid',np.ones(len(keep),bool)),('common756',keep)]:
        axes=np.ix_(selector,selector)
        initial=original[axes]
        order=np.argsort(initial.sum(1),kind='stable')
        row={}
        for name,m in [('free',initial),('restricted',limited[axes])]:
            # Sorting by sums of the original integer matrix avoids spurious tie breaks.
            ranked=np.argsort(m.sum(1),kind='stable')
            f=m/game.DEN
            v=decompose(f)
            if key=='grid':
                assert v['orders']['cycle']==(5259430 if name=='free' else 5008021)
            row[name]=dict(full=v,fixed=profile(f,order),reordered=profile(f,ranked))
            print(key,name,stats(f),flush=True)
            for tag in ['fixed','reordered']:
                print(tag,[(round(h['cycle_rate'],5),round(h['rms'],5),round(h['fraction'],4)) for h in row[name][tag]],flush=True)
        out[key]=row
    # Matched sets of strategies. Remove behaviorally indistinguishable policies
    # under each rule for Nash clustering, following the original methodology.
    for name,m in [('free',original),('restricted',limited[np.ix_(keep,keep)])]:
        ix=np.sort(np.unique(m,axis=0,return_index=True)[1])
        z=clusters(m[np.ix_(ix,ix)]/game.DEN)
        out['nash_'+name]=z
        print('clusters',name,len(m),len(ix),z['complete'],z.get('n_layers'),z.get('max_support'),z.get('reason'),flush=True)
    # Rule dial on all 1296 labels and, separately, one per behavior.
    raw=[]
    for cutoff in [2,4,5,6,7,8,9,10,11,12,13]:
        m,code=game.exact(game.GRID,cutoff)
        idx=mask(cutoff)
        assert len(np.unique(code[idx],axis=0))==len(np.unique(code,axis=0))
        f=m/game.DEN
        v=stats(f)
        ix=np.sort(np.unique(m,axis=0,return_index=True)[1])
        q=stats(f[np.ix_(ix,ix)]) if len(ix)<len(f) else v
        raw.append(dict(cutoff=cutoff,all_labels=v,distinct_payoff_rows=q))
    out['rule_dial']=raw
    # Fixed seven strategies from S7, no player changes under either rule.
    out['seven']={}
    for label,k in [('free',2),('restricted',8)]:
        m,_=game.exact(game.FIXED,k)
        score=m/game.DEN
        out['seven'][label]=dict(full=decompose(score),nash=clusters(score))
    save('dice_components.json',out)
if __name__=='__main__':run()
