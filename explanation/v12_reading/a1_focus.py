"""Additional paired summaries: causal claims are not identified by these offline data."""
import numpy as np
from a1_decisions import d,averages,add,export,LEVELS,groups,pairs

def run():
    rows=[];line=[];diffs=[]
    y=d.loss.astype(float);ev=d.ev.astype(float)
    gt=ev[:,3]-y[:,3];gap=gt[:,None]-ev+y
    cost=ev[:,0]-ev[:,2];saved=y[:,0]-y[:,2];gain=saved-cost
    def bins():
        for lo in range(1,16,2):
            yield f'{lo}-{lo+1}' if lo<15 else '15+', (d.t>=lo)&((d.t<=lo+1)|(lo==15))
    for k,sel in bins():
        z=sel&~d.fb
        row=dict(turns=k,total=sum(sel),eligible=sum(z),n_games=len(np.unique(d.game[z])))
        for key,values in zip(['cost','saved','gain','gap0','gap1','changed'],
                        averages(d.game[z],[v[z] for v in [cost,saved,gain,gap[:,0],gap[:,2],d.choice[:,0]!=d.choice[:,2]]])):
            add(row,key,values)
        line.append(row)
    contrasts={}
    for k,m in list(groups())+list(bins()):
        i=m&~d.fb
        quantities=[gain,gap[:,0],gap[:,2],d.anydanger, d.ri.any(1),gain*d.ri.any(1),
                    ((y[:,0]>0)&(y[:,2]==0)),(y[:,0]==0)&(y[:,2]>0),gap[:,4],
                    (y[:,0]>0),(y[:,2]>0)]
        vals=averages(d.game[i],[v[i] for v in quantities])
        row=dict(group=k,n_all=int(m.sum()),n=int(i.sum()),n_game=len(np.unique(d.game[i])),n_fb=int((m&d.fb).sum()),
                 changes=int((i&(d.choice[:,0]!=d.choice[:,2])).sum()))
        for key,stat in zip(['gain','gap0','gap1','danger_share','riichi_share','riichi_part','avoided','introduced','attack_gap','had_risk0','had_risk1'],vals):
            add(row,key,stat)
        for name,num,den in [('gap_closed',vals[0],vals[1]),('from_riichi',vals[5],vals[0]),
                             ('attack_to_L1',(vals[8]-vals[2]),vals[8])]:
            if np.all(den>0) and (name=='from_riichi' or den[0]>1) and row['n']>=1000:
                ratio=num/den; add(row,name,ratio)
                if name=='gap_closed':contrasts[k]=ratio
        diffs.append(row)
    for a,b in [('late','early'),('late','middle'),('middle','early')]:
        row=dict(group=a+' minus '+b)
        add(row,'gap_closed',contrasts[a]-contrasts[b])
        diffs.append(row)
    for i,j in pairs:
        switched=(d.choice[:,i]!=d.choice[:,j])&~d.fb
        delta=ev[:,i]-ev[:,j]
        save=y[:,i]-y[:,j]
        for name,subset in [('changed',switched),('more_attack',switched&(delta<0)),('more_defense',switched&(delta>0)),
                            ('same_attack',switched&(delta==0)),('more_than_10',switched&(delta< -10)),
                            ('less_than_10',switched&(delta>10)),('within_10',switched&(abs(delta)<=10))]:
            v=save[subset]-delta[subset]
            row=dict(comparison=LEVELS[i]+'->'+LEVELS[j],group=name,n=int(subset.sum()),games=len(np.unique(d.game[subset])),
                     benefit=int((v>1e-5).sum()),harm=int((v< -1.e-5).sum()),
                     smaller_payment=int((save[subset]>0).sum()),larger_payment=int((save[subset]<0).sum()),
                     same_payment=int((save[subset]==0).sum()))
            for key,z in zip(['cost','saved','gain'],averages(d.game[subset],[delta[subset],save[subset],v])):
                add(row,key,z)
            rows.append(row)
    export('turn_bins',line);export('switch_direction',rows);export('relative',diffs)
    print('groups',len(line),len(rows),len(diffs))
if __name__=='__main__':run()
