import json,glob,os
for d in sorted(glob.glob('runs/v9/L*')):
    rows=[json.loads(l) for l in open(d+'/metrics.jsonl')]
    print(os.path.basename(d))
    print('  '+' '.join(f"{r['iteration']}:{r['branch']['done']}/{r['branch']['selected']}|{r['branch']['jobs']//1000}k|{r['branch']['seconds']:.0f}|{r['sec_total']:.0f}" for r in rows))
