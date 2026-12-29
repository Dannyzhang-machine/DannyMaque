"""One row per real choice. All scores paired on the same human hand. Aggregate later."""
from hand_paths import *
def best(p,mask,second):
    v=np.where(mask,p,-np.inf)
    return np.where(mask&(v==v.max(1,keepdims=True)),second,-np.inf).argmax(1)
def top(p,valid,hit):
    tied=valid&(p==np.where(valid,p,-np.inf).max(1,keepdims=True))
    return (tied&hit).sum(1)/tied.sum(1).clip(min=1)
def collect():
    c=load(O/'config.json'); idx=load(ROOT/'explanation/runs/paper_3090/human_data/index.json')
    tags=c['order'][:3]
    blocks={}
    for g,u in enumerate(c['source_ids']):
        with np.load(O/'raw'/('%05d.npz'%u)) as f:
            id=f['id']; n=len(id); ii=np.arange(n)
            legal=f['legal'];attack=f['attack'].astype('d');win=f['win']
            pay=f['pay']; T=f['tenpai'];ri=f['riichi'];op=f['open_count']
            labels=pay>0; danger=labels.any(1)
            cost=pay.sum(1);Q=attack-cost
            safe=f['safe'][:,:,np.r_[np.arange(34),4,13,22]]
            assert not (safe&labels).any()
            a=best(attack,legal,win);o=best(Q,legal,win)
            qbest=Q[ii,o]
            real=f['choice'];assert np.array_equal(o,real[:,3])
            take=labels.any(2)
            b=T.argmax(1)
            row=dict(game=np.full(n,g),selected=np.full(n,any(x!='other_human' for x in idx[u]['seats'])),
                     event=id[:,1],actor=id[:,2],hand=id[:,3],turn=id[:,7],sh=id[:,8],declare=id[:,10],
                     fallback=f['fallback'],ready=T.sum(1),ri=ri.sum(1),open=(op>0).sum(1),open_t=((op>0)&T).sum(1),
                     threats=take.sum(1),declared=(take&ri).sum(1),open_hit=(take&(op>0)).sum(1),
                     num=legal.sum(1),bad=danger.sum(1),atmax=(legal&(attack==attack[ii,a,None])).sum(1),
                     allbest=(~(legal&(attack==attack[ii,a,None]))|danger).all(1),opp=b,
                     price=cost[ii,a],a_ev=attack[ii,a],gain=qbest-Q[ii,a],loss=cost[ii,o],
                     oracle_cost=attack[ii,a]-attack[ii,o],random_b=danger.sum(1)/legal.sum(1))
            for l,tag in enumerate(tags):
                p=f[tag+'_ron'];tp=f[tag+'_tenpai'];v=f[tag+'_payment']
                for suff,risk in [('',(p*v).sum(1)),('safe',(p*v*(~safe)).sum(1))]:
                    ch=best(attack-risk,legal,win)
                    if not suff:assert np.array_equal(ch,real[:,l])
                    for key,val in dict(action=ch,bill=cost[ii,ch],regret=qbest-Q[ii,ch],
                                        give=attack[ii,a]-attack[ii,ch]).items():
                        row[key+suff+str(l)]=val
                # Identify a tenpai opponent, a dangerous tile with identity supplied,
                # or both in order. Hits are scored only in relevant cohorts.
                known=top(p[ii,b],legal,danger)
                high=tp==tp.max(1,keepdims=True)
                seat=(high&T).sum(1)/high.sum(1)
                for key,val in dict(seat=seat,known=known,both=seat*known,
                        tile=top(p.sum(1),legal,danger),pt=tp.max(1),pttrue=tp[ii,b],
                        direct=top(f[tag+'_any_ron'][:,np.r_[np.arange(34),4,13,22]],legal,danger),
                        declaredguess=top(p[ii,b],legal&~safe[ii,b],danger),
                        randnon=danger.sum(1)/(legal&~safe[ii,b]).sum(1).clip(min=1)).items():
                    row[key+str(l)]=val
            for k,x in row.items():blocks.setdefault(k,[]).append(x)
            if not g%250:print(g,flush=True)
    data={k:np.concatenate(x) for k,x in blocks.items()}
    np.savez(A/'decisions.npz',**data)
    print(len(data['actor']))
if __name__=='__main__':collect()
