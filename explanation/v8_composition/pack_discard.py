"""Collect all complete old-state counterfactuals after validating their provenance."""
from discard_options import ROOT,HERE,W,schedule,sha,np,json

def run():
    jobs=schedule()
    assert len(jobs)==len(list(ROOT.glob('*.npz')))==628
    nrows=[]
    choices=[]
    queries=[]
    traces=[]
    protocol=sha(HERE/'discard_plan.md')
    reference=sha(HERE/'responses.npz')
    source=sha(HERE/'discard_options.py')
    for j,(k,s,files) in enumerate(jobs):
        path=ROOT/f'{s}.npz'
        with np.load(path,allow_pickle=False) as z:
            assert str(z['protocol'])==protocol and str(z['code'])==source
            assert str(z['original'])==sha(W/path.name)
            assert int(z['seed'])==s and int(z['source'])==k
            a=z['candidates']
            b=z['queries']
            assert a.shape[1]==6 and b.shape[1]==17 and a.dtype==b.dtype==np.int16
            assert len(z['counts'])==len(files)
            assert np.array_equal(z['counts'].sum(0),[len(a),len(b)])
            assert float(z['start'])<float(z['stop'])
            for i,((na,nb),verified) in enumerate(zip(z['counts'],z['verified'])):
                nrows.append([k,s,i,int(na),int(nb),*map(int,verified)])
            traces.append([k,s,int(z['start']),int(z['stop'])])
            choices.append(a)
            queries.append(b)
    a=np.vstack(choices); b=np.vstack(queries)
    assert a[:,4].sum()==len(b)
    out=HERE/'discard.npz'
    np.savez_compressed(out,decisions=a,replies=b,ids=nrows,protocol=protocol,reference=reference)
    data=dict(archive=sha(out),source=source,protocol=protocol,reference=reference,
              decisions=len(a),replies=len(b),games=len(nrows),progress=traces)
    (HERE/'discard_metadata.json').write_text(json.dumps(data)+'\n')
    print('valid',len(nrows),len(a),len(b),data['archive'])
if __name__=='__main__':run()
