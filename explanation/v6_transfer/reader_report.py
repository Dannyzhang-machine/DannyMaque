"""Paired C2 tests at equal player weights, clustering on entire matches."""
import numpy as np, json
from scoring import REPORT
def analyze(path):
    with np.load(path/'reader.npz') as x:
        c=x['counts']
        names=list(x['metrics'])
    assert c.shape==(530,6,28) and c[:,:,0].sum()==62202
    v=c.sum(0)
    np.testing.assert_array_equal(v[:,0],[9120,6650,14589,9948,11592,10303])
    np.testing.assert_array_equal(v[:,1],v[:,9]+v[:,10])
    np.testing.assert_array_equal(v[:,4],v[:,9]+v[:,11])
    np.testing.assert_array_equal(v[:,4],v[:,12]+v[:,13])
    np.testing.assert_array_equal(v[:,0],v[:,19]+v[:,21]+v[:,23])
    np.testing.assert_array_equal(v[:,4],v[:,20]+v[:,22]+v[:,24])
    def rates(a):
        a=np.moveaxis(a,-1,0)
        n,t,at,rt,f=a[:5]
        r={
          'target_only_objective':t/n,'attack_and_target':at/n,'all_risks':rt/n,'full':f/n,
          'decrease_by_attack_alone':(t-at)/n,'decrease_by_other_risks_alone':(t-rt)/n,
          'decrease_by_attack_given_all_risks':(rt-f)/n,'decrease_by_others_given_attack':(at-f)/n,
          'joint_decrease':(t-f)/n,'factorial_contrast':(f-rt-at+t)/n,
          'mean_attack_contribution':.5*(t-at+rt-f)/n,'mean_other_contribution':.5*(t-rt+at-f)/n,
          'both_switch':a[9]/n,'switch_only_target':a[10]/n,'switch_only_full':a[11]/n,
          'target_also_given_full':a[9]/f,'margin_exceeds_any_correction':a[14]/n,
          'gap_le10':a[19]/n,'gap_gt10_le100':a[21]/n,'gap_gt100':a[23]/n,
          'switch_given_gap_le10':a[20]/a[19],'switch_given_gap_gt10_le100':a[22]/a[21],
          'switch_given_gap_gt100':a[24]/a[23],
          'gap_le10_given_switch':a[20]/f,'gap_gt100_given_switch':a[24]/f}
        for j in range(5,9): r[names[j]]=a[j]/n
        return {k:100*z for k,z in r.items()}
    pt=rates(v)
    rng=np.random.default_rng(2026112900)
    chunks=[]
    for _ in range(20):
        w=rng.multinomial(530,[1/530]*530,size=500)
        b=(w.astype(float)@c.reshape(530,-1)).reshape(-1,6,28)
        chunks.append(np.array([z.mean(1) for z in rates(b).values()]))
    samples=np.concatenate(chunks,axis=1)
    out={'n_games':len(c),'n_decisions':int(v[:,0].sum()),'events':dict(zip(names,v.sum(0).tolist())),
         'equal_player_percent':{k:dict(mean=x.mean(),by_target=x.tolist(),
             ci95=np.quantile(samples[j],[.025,.975]).tolist()) for j,(k,x) in enumerate(pt.items())}}
    np.testing.assert_allclose(np.round([pt['target_only_objective'].mean(),pt['full'].mean(),pt['joint_decrease'].mean()],2),[10.19,3.18,7.01])
    (path/'reader.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    return out

if __name__=='__main__':
    out=analyze(REPORT)
    print(out['events'])
    for k,v in out['equal_player_percent'].items():
        print(k,round(v['mean'],4),np.round(v['ci95'],4))
