"""Pool the shared imitation network requests without giving the actors access to seat identity."""
import time
import numpy as np
from common import KAN_SELECT_ROW
class Pooled:
    engine_type='mortal'
    name='policy_router'
    enable_quick_eval=True
    is_oracle=False
    version=4
    enable_rule_based_agari_guard=False
    branch_actions_only=True
    gpu_sp=False
    def __init__(self,bots,s):
        self.bots=bots
        ids=np.asarray(s).ravel()
        self.sixway_order=ids[ids<3]
    def react_batch(self,*args):raise RuntimeError('Native action-only interface required')
    def react_actions(self,obs,masks,owners):
        # Owners are the indices assigned by Table::run_games after deduplication.
        # Routing occurs outside all networks. No record IDs go into their features.
        assert owners is not None and len(owners)==len(obs)
        group=self.sixway_order[owners]
        ans=np.full(len(obs),-1,dtype='i')
        explicit=group!=2
        ans[explicit&masks[:,43]]=43
        kan=obs[:,KAN_SELECT_ROW,0]>.5
        dc=masks[:,:37].any(1)
        claim=(~dc&masks[:,38:43].any(1))|kan
        send=np.flatnonzero(((group==2)|claim|masks[:,42])&(ans<0))
        if len(send):
            pred=np.array(self.bots[2].react_actions(obs[send],masks[send],None))
            use=(group[send]==2)|claim[send]|(pred==42)
            ans[send[use]]=pred[use]
        for role in (0,1):
            take=np.flatnonzero((group==role)&dc&(ans<0))
            if not len(take):continue
            bot=self.bots[role]
            t=time.perf_counter()
            ans[take]=bot.score(obs[take],masks[take])
            bot.times['seconds']+=time.perf_counter()-t
            bot.times['calls']+=1
            bot.times['rows']+=len(take)
        rem=np.flatnonzero(ans<0)
        if len(rem):
            ans[rem]=np.where(masks[rem,45],45,np.where(masks[rem,44],44,masks[rem].argmax(1)))
        assert masks[np.arange(len(ans)),ans].all()
        return ans.tolist()
