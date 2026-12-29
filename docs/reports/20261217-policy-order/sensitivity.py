"""Additional exploratory checks of sign, scoring error and lineup-specific choice."""
import csv
from diagnostics import *
from scipy.stats import t as student
from scipy.special import expit

def chooser(train,te):
    # Each decision uses only the training walls.
    z=train.mean(0)
    return (te*((z>=0).astype(float)-float(z.mean()>=0))).mean(1)

def ordinal(K,Y,names,V,N):
    d=matched(K[:N],Y)
    s=rating(V.mean(0))
    pairs=sorted(d.keys(),key=lambda k:abs(s[k[0]]-s[k[1]]))
    out=[]
    adapt,reverse,early=[],[],[]
    heterogeneity=[]
    grouped=[]
    for i,j in pairs:
        entries=d[i,j]
        hi,lo=(i,j) if s[i]>s[j] else (j,i)
        x=np.stack([v for _,v in entries],axis=1)*np.sign(s[i]-s[j])
        entry=dict(hi=names[hi],lo=names[lo],gap=float(s[hi]-s[lo]),orders=len(entries))
        te=x[300:]
        avg=te.mean(1)
        pos=interval(avg)
        entry.update(test_gain=pos['mean'],lower=pos['ci95'][0],upper=pos['ci95'][1],
                     positive_contexts=int((te.mean(0)>0).sum()))
        out.append(entry)
        grouped.append(te)
        if x.shape[1]>1:
            adapt.append(chooser(x[:300],x[300:]))
            reverse.append(chooser(x[300:],x[:300]))
            early.append(chooser(x[:200],x[200:]))
            h=x-x.mean(1,keepdims=True)
            heterogeneity.append(ms(h.mean(0))-h.var(0,ddof=1).mean()/len(h))
    if N==67:
        with (here/'matched_pairs.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
    z=np.stack([x.mean(1) for x in grouped],axis=1)
    m=z.shape[1]//2
    def group(x):
        return dict(pairs=x.shape[1],positive=int((x.mean(0)>0).sum()),contrast=interval(x.mean(1)))
    return dict(all_pairs=group(z),small_gap=group(z[:,:m]),large_gap=group(z[:,m:]),
                cutoff_midpoint=(out[m]['gap']+out[m-1]['gap'])/2,
                large_minus_small=interval(z[:,m:].mean(1)-z[:,:m].mean(1)),
                by_context=interval(np.concatenate(grouped,axis=1).mean(1)),
                repeat_pairs=len(adapt),repeated_pair_heterogeneity_sq=float(np.mean(heterogeneity)),
                separate_minus_common_on_repeated_pairs=interval(np.mean(adapt,axis=0)),
                reverse300=interval(np.mean(reverse,axis=0)),
                early200=interval(np.mean(early,axis=0)))

def baseline(V):
    a,b=V[:100].mean(0),V[100:]
    lin=np.subtract.outer(rating(a),rating(a))
    theta=btfit(a)
    bt=3*(expit(np.subtract.outer(theta,theta))-.5)
    sel=~np.eye(len(a),dtype=bool)
    diff=((b-lin)**2-(b-bt)**2)[:,sel].mean(axis=1)
    return interval(diff)

def pairs_report(K,Y,names):
    d=matched(K,Y)
    # Search diagnostic for the preselected pair, align by unordered trios in old data.
    out=[]
    for others in [['pi0','Clone_Menzen','MortalC'],['pi0','rl_v1','saint3']]:
        ix=[names.index(opp) for opp in others]
        entries=[]
        for actor in ['Clone_Furo','m582500']:
            a=names.index(actor)
            matches=[k for k,t in enumerate(K) if set(t)==set(ix+[a])]
            assert len(matches)==1
            k=matches[0]
            pos=K[k].tolist().index(a)
            entries.append(dict(table_id=k+1,opponents=[names[K[k,(pos+i)%4]] for i in [1,2,3]],
                                col=k*4+pos))
        y=Y[:,entries[0]['col']]-Y[:,entries[1]['col']]
        out.append(dict(cells=entries,means=[y[:300].mean(),y[300:].mean(),y.mean()]))
    return out

if __name__=='__main__':
    names,K,ranks,V,full=read()
    Y=(1.5-ranks.mean(2)).reshape(600,-1)
    out=dict(ordered_67=ordinal(K,Y,names,V,67),ordered_48=ordinal(K,Y,names,V,48),
             old_screen=pairs_report(K,Y,names),MSE_gain_BT_original=baseline(full),
             MSE_gain_BT_strong=baseline(V))
    (here/'sensitivity.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(out,indent=1))
