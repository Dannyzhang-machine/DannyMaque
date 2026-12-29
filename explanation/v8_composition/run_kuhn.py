from kuhn_exact import *
from pathlib import Path
import json, time, sys
here=Path(__file__).resolve().parent
REPORT=here if (here/'kuhn_benchmark.json').exists() else here.parents[1]/'docs/reports/20261217-composition'
def run():
    known=json.loads((REPORT/'kuhn_benchmark.json').read_text())
    out={}
    for r in RULES:
        t=time.time()
        co=coefficients(r)
        out[r]={}
        for utility in ['rank','quarter_chips']:
            d=summary(r,co,utility)
            if utility=='rank':
                np.testing.assert_allclose(d['matrix'],known[r],atol=1e-13)
            out[r][utility]=d
            print(r,utility,d['n_distinct'],[[round(d[m][k]['mean'],6) for k in ['VH','VD','J','gamma']] for m in ['fixed7','full']],
                  'maxJ',round(d['full']['J']['max'],5),'maxD',round(d['full']['VD']['max'],5),round(time.time()-t,1),flush=True)
    (REPORT/'kuhn_exact.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':run()
