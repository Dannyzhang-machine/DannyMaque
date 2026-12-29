from common8 import *
def run():
    with np.load(REPORT/'style.npz') as d:
        a=d['totals']
        assert a.shape==(200,4,6,5)
        assert d['opponents'].tolist()==list(OPP)
        refs=d['references'].tolist()
    def rates(v):return (v[...,1:]/v[...,0,None]).mean(axis=-2)
    obs=rates(a.sum(0))
    rng=np.random.default_rng(261217)
    boot=rates((rng.multinomial(200,np.full(200,.005),size=10000)@a.reshape(200,-1)).reshape(-1,4,6,5))
    val=dict(types=OPP,common=refs,hands=a.sum((0,2))[:,0],matches_per_type=4800,labels=['call','riichi','win','deal_in'],
        point=obs,ci95=np.quantile(boot,[.025,.975],axis=0),
        paired_call_gap_AB=obs[0,0]-obs[1,0],call_gap_AB_ci95=np.quantile(boot[:,0,0]-boot[:,1,0],[.025,.975]))
    tofile('styles.json',val)
    print(obs,val['call_gap_AB_ci95'])
if __name__=='__main__':run()
