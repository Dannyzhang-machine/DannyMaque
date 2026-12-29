"""Analyze the complete paired experiments and produce the figures on the 4080."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata

from settings import BOOT, FIX, HUMANS, OUT, SEED, SPECS, TABLES, read, write
from census import IDX


def ci(v):
    return np.quantile(v,[.025,.975],axis=0).T.tolist()


def weights(n):
    return np.random.default_rng(SEED).multinomial(n,np.full(n,1/n),size=BOOT).astype(float)/n


def finish(stage, result, note):
    out=OUT/stage
    out.mkdir(parents=True,exist_ok=True)
    (out/"README.md").write_text(f"# {stage}\n\n{note}\n",encoding="utf8")
    write(out/"summary.json",result)


def joint_fig():
    h=read(OUT/"A2/human/summary.json");a=read(OUT/"A2/ai/summary.json")
    summary={"human":h,"ai":a}
    note="Raw ECE (ron / tenpai): "+", ".join(
        f"{k} {v['ron']['raw']['ece']:.4f} / {v['tenpai']['raw']['ece']:.4f}" for k,v in summary.items())
    finish("A2",summary,note+". Fifteen equal-count bins. Temperature fits used the corresponding validation split only. Each set has a calibration.png.")


def rank_corr(x,y):
    good=np.isfinite(x)&np.isfinite(y)
    x,y=x[good],y[good]
    if len(x)<3 or not x.std() or not y.std():
        return {"n":len(x),"rho":None,"ci95":None}
    def corr(a,b):
        ra=rankdata(a,axis=-1);rb=rankdata(b,axis=-1)
        ra-=ra.mean(-1,keepdims=True);rb-=rb.mean(-1,keepdims=True)
        den=np.sqrt((ra*ra).sum(-1)*(rb*rb).sum(-1))
        return np.divide((ra*rb).sum(-1),den,out=np.full_like(den,np.nan),where=den>0)
    rng=np.random.default_rng(SEED)
    sims=[]
    for _ in range(0,BOOT,100):
        ix=rng.integers(len(x),size=(100,len(x)))
        sims.append(corr(x[ix],y[ix]))
    return {"n":len(x),"rho":float(corr(x,y)),"ci95":ci(np.concatenate(sims)[np.isfinite(np.concatenate(sims))])}


def human_report(mode):
    from human import replay_jobs
    parts=defaultdict(lambda:np.zeros(8 if mode=="A1" else 7))
    games=0;skips=Counter();blocks=[]
    for path,_ in replay_jobs(mode):
        data=read(path)
        games+=data["games"];skips.update(data["skipped"])
        for k,v in data["rows"]:
            parts[tuple(k)]+=v
        if mode=="C2":blocks.extend(data["game_blocks"])
    out=OUT/mode
    if mode=="C2":
        models=["L1",*HUMANS]
        values=np.asarray([[parts[(p,m)] for p in HUMANS] for m in models])
        if np.any(values[:,:,0]==0):
            raise ValueError("No qualified C2 decisions for a reader/target")
        mats={}
        off=np.arange(7)[:,None]!=1+np.arange(6)[None,:]
        off[0]=False
        stats={}
        pergame=np.zeros((len(blocks),7,6,7))
        for i,game in enumerate(blocks):
            for (h,m),v in game["rows"]:
                pergame[i,models.index(m),HUMANS.index(h)]=v
        if not np.array_equal(pergame.sum(0),values):raise ValueError("C2 game-block totals differ")
        rng=np.random.default_rng(SEED)
        by_game=defaultdict(list)
        for _ in range(0,BOOT,100):
            w=rng.multinomial(len(blocks),np.full(len(blocks),1/len(blocks)),size=100)
            summed=(w@pergame.reshape(len(blocks),-1)).reshape(100,7,6,7)
            den=np.maximum(summed[:,:,:,0],1)
            for pos,key in [(1,"safest"),(4,"rule")]:
                extra=100*(summed[:,:,:,pos+1]-summed[:,:,:,pos+2])/den
                change=100*summed[:,:,:,pos]/den
                for label,vals in [("wrong_reader_macro_change_pct",change[:,off].mean(1)),
                                   ("wrong_reader_extra_ron_per_100",extra[:,off].mean(1)),
                                   ("l1_macro_change_pct",change[:,0].mean(1)),
                                   ("l1_extra_ron_per_100",extra[:,0].mean(1))]:
                    by_game[(key,label)].append(vals)
        for j,key in [(1,"safest"),(4,"rule")]:
            changed=100*values[:,:,j]/values[:,:,0]
            diff=100*(values[:,:,j+1]-values[:,:,j+2])/values[:,:,0]
            mats[key]=dict(change_pct=changed.tolist(),excess_ron_per_100=diff.tolist(),
                           actual_ron_per_100=(100*values[:,:,j+1]/values[:,:,0]).tolist())
            stats[key]=dict(wrong_reader_macro_change_pct=float(changed[off].mean()),
                            l1_macro_change_pct=float(changed[0].mean()),
                            wrong_reader_extra_ron_per_100=float(diff[off].mean()),
                            l1_extra_ron_per_100=float(diff[0].mean()))
            stats[key]["game_bootstrap_ci95"]={label:ci(np.concatenate(by_game[key,label])) for label in tuple(stats[key])}
            assert np.all(np.diag(changed[1:])==0)
            fig,ax=plt.subplots(figsize=(7,5))
            im=ax.imshow(changed,aspect="auto",cmap="viridis")
            for i in range(7):
                for k in range(6):
                    ax.text(k,i,f"{changed[i,k]:.1f}",ha="center",va="center",color="white" if changed[i,k]<changed.max()*.55 else "black")
            ax.set(xticks=np.arange(6),xticklabels=HUMANS,yticks=np.arange(7),yticklabels=models,
                   xlabel="Target player",ylabel="Reader",title=f"{key.capitalize()} discard changed (%)")
            fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(out/(key+".png"),dpi=160);plt.close(fig)
        cfg=read(FIX/"calib/reader_rank.json")
        result=dict(targets=HUMANS,readers=models,games=games,qualified_per_target=values[0,:,0].tolist(),
                    matrices=mats,averages=stats,skipped=dict(skips),risk_scale=cfg["risk_scale"],
                    rule="All readers use the existing rank-rule calibration. Change the target's risk head only; other opponents use L1. A tile is non-genbutsu against the named target. Use all legal discards after the menu passes the filter. Ron truth is legal yaku/furiten-aware ron to the named target.")
        finish(mode,result,f"Across off-diagonal specialists, the safest discard changed {stats['safest']['wrong_reader_macro_change_pct']:.2f}% and the rule discard changed {stats['rule']['wrong_reader_macro_change_pct']:.2f}%. Paired excess ron from rule choices was {stats['rule']['wrong_reader_extra_ron_per_100']:.3f} per 100 eligible decisions.")
        return

    players=read(IDX/"players.json")
    def divide(x,n):
        return float(x/n) if n else None
    def stats(a):
        return dict(n=int(a[0]),agreement=divide(a[1],a[0]),disagreement=divide(a[0]-a[1],a[0]),
                    ev_pairs=int(a[2]),human_ev_loss=divide(a[3],a[2]),it240_ev_loss=divide(a[4],a[2]),
                    human_push=divide(a[5],a[0]),human_safer=divide(a[6],a[0]),same_risk=divide(a[7],a[0]))
    rows={}
    for p,info in players.items():
        rows[p]=dict(paired=info["paired"],history_rank=divide(info["history"][6],info["history"][0]),
                     future_rank=divide(info["future"][6],info["future"][0]))
        for name,confs,menus in [("primary",[1],[0,1]),("all",[0,1],[0,1]),("flexible_primary",[1],[1])]:
            rows[p][name]={lab:stats(sum((parts[(p,t,c,m)] for c in confs for m in menus),np.zeros(8)))
                           for t,lab in enumerate(["quiet","middle","threat"])}
    paired=[r for r in rows.values() if r["paired"]]
    def column(group,key):
        return np.array([r["primary"][group][key] for r in paired],dtype=float)
    xx=column("quiet","human_ev_loss");yy=column("threat","disagreement")
    ranks={s:np.array([r[s+"_rank"] for r in paired],dtype=float) for s in ["history","future"]}
    def spread(x):
        x=x[np.isfinite(x)]
        if not len(x):return {"n":0}
        mean=x.mean(); q=np.quantile(x,[.25,.75])
        return dict(n=len(x),mean=float(mean),sd=float(x.std(ddof=1)) if len(x)>1 else None,
                    iqr=float(np.diff(q)[0]),iqr_over_mean=divide(np.diff(q)[0],mean))
    fig,ax=plt.subplots(figsize=(6,4.5))
    sc=ax.scatter(xx,100*yy,c=ranks["history"],s=14,alpha=.7)
    ax.set(xlabel="No-threat human EV loss (points per discard)",ylabel="Threat disagreement (%)")
    fig.colorbar(sc,ax=ax,label="Historical mean placement");fig.tight_layout();fig.savefig(out/"scatter.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(6.5,3.7))
    for ax,v,lab in zip(axes,[xx,yy*100],["No-threat EV loss (points)","Threat disagreement (%)"]):
        ax.boxplot(v[np.isfinite(v)]);ax.set(ylabel=lab,xticks=[])
    fig.tight_layout();fig.savefig(out/"boxplots.png",dpi=160);plt.close(fig)
    write(out/"players.json",rows)
    result=dict(history_eligible=read(IDX/"cohort_counts.json")["history_100"],paired=len(paired),games=games,skipped=dict(skips),
                coverage={lab:sum(r["primary"][lab]["n"] for r in paired) for lab in ["quiet","middle","threat"]},
                quiet_ev_pairs=sum(r["primary"]["quiet"]["ev_pairs"] for r in paired),
                spread={"ev":spread(xx),"disagreement":spread(yy)},
                correlation={s:{"ev":rank_corr(xx,v),"disagreement":rank_corr(yy,v)} for s,v in ranks.items()},
                definition="Primary statistics use confidence >=0.60 after conditioning on legal discards. The cohort exactly matches the former 100+ history / 30+ future overlap in human_styles.py. Omitted v4 DP candidates or high-shanten tables are excluded from EV denominators; singleton regret is exactly zero. Counts and free-choice sensitivity by player.")
    finish(mode,result,f"{len(paired)} cross-year players. Between-player SD: {result['spread']['ev'].get('sd')} EV points and {result['spread']['disagreement'].get('sd')} disagreement fraction. See players.json for denominators.")


def optimum(y,grid):
    # y[..., fitted-grid]: all outcomes are oriented for maximization.
    design=np.stack([grid**2,grid,np.ones(len(grid))],axis=1)
    coeff=y @ np.linalg.pinv(design).T
    a,b,c=np.moveaxis(coeff,-1,0)
    with np.errstate(divide="ignore",invalid="ignore"):
        vertex=np.clip(-b/(2*a),grid[0],grid[-1])
    def val(d):
        return (a*d+b)*d+c
    edge=np.where(val(grid[0])>=val(grid[-1]),grid[0],grid[-1])
    d=np.where(a < -1e-12,vertex,edge)
    d=np.where((np.abs(a)<1e-12)&(np.abs(b)<1e-12),0,d)
    return d,val(d)-c,coeff


def c3_report():
    from arena import collect
    grid=np.array(read(OUT/"C3_pilot/summary.json")["formal_deltas"])
    z=int(np.flatnonzero(grid==0)[0]);w=weights(500)
    combos=[("it240",o) for o in TABLES]+[("saint3","S42")]
    result={};boots={};deltas={};benefits=defaultdict(list);gain_draws=defaultdict(list)
    fig,axes=plt.subplots(1,3,figsize=(16,4.4))
    control2=axes[2].twinx()
    for base,opp in combos:
        vals=[collect("C3",base,opp,float(d),500) for d in grid]
        name=base+"__"+opp
        item={}; opt={}; coeffs={}
        for metric,k,orient in [("rank",0,-1.),("saint3",1,1.)]:
            Y=np.stack([a[k].mean(axis=1) for a in vals],axis=1)
            paired=orient*(Y-Y[:,[z]])
            q,bound,coeff=optimum(paired.mean(0),grid)
            ds,gains,co=optimum(w@paired,grid)
            # Fitted gains: positive means better rank / more S3 points.
            opt[metric]=(q,ds);coeffs[metric]=(coeff,co)
            item[metric]=dict(average=Y.mean(0).tolist(),paired_gain=paired.mean(0).tolist(),
                              paired_gain_ci95=ci(w@paired),delta_star=float(q),delta_ci95=ci(ds),
                              gain=float(bound),gain_ci95=ci(gains),best_on_boundary=bool(q in (grid[0],grid[-1])))
            if base=="it240":
                benefits[metric].append(float(bound));gain_draws[metric].append(gains)
            ax=(axes[k] if base=="it240" else (axes[2] if k==0 else control2))
            label=opp if base=="it240" else metric
            line=ax.plot(grid,Y.mean(0),marker="o",ms=3,label=label,linestyle="-" if base=="it240" or k==0 else "--")[0]
            ax.scatter([q],[Y.mean(0)[z]+orient*bound],color=line.get_color(),marker="x")
            boots[(name,metric)]=ds
            deltas[(name,metric)]=float(q)
        qr,br=opt["rank"];qs,bs=opt["saint3"]
        co,bc=coeffs["saint3"]
        def eval_difference(c,x,y):
            return c[...,0]*(x*x-y*y)+c[...,1]*(x-y)
        rg=float(eval_difference(co,qs,qr))
        bgr=eval_difference(bc,bs,br)
        item["settlement_shift"]=dict(delta=float(qs-qr),ci95=ci(bs-br),saint3_gain_vs_rank_optimum=rg,
                                       gain_ci95=ci(bgr))
        if base=="it240":
            benefits["rule_saint3"].append(rg);gain_draws["rule_saint3"].append(bgr)
        result[name]=item
    for ax,title,y in zip(axes,["Placement","Saint-3","Saint-3 policy vs S42"],["Mean placement","Mean S3 points","Mean placement"]):
        ax.set(xlabel="Risk adjustment δ",ylabel=y,title=title)
        ax.axvline(0,color=".7",lw=.7)
        ax.legend(fontsize=7,loc="best")
    control2.set_ylabel("Mean S3 points");control2.legend(loc="lower right",fontsize=7)
    fig.tight_layout();fig.savefig(OUT/"C3/curves.png",dpi=160);plt.close(fig)
    pairs={}
    for a,b in combinations(TABLES,2):
        pairs[a+"/"+b]={}
        for m in ("rank","saint3"):
            k1,k2=("it240__"+a,m),("it240__"+b,m)
            pairs[a+"/"+b][m]=dict(delta_star_difference=deltas[k1]-deltas[k2],ci95=ci(boots[k1]-boots[k2]))
    av={m:{"mean":float(np.mean(b)),"ci95":ci(np.mean(gain_draws[m],axis=0))} for m,b in benefits.items()}
    finish("C3",dict(grid=grid.tolist(),cells=result,opponent_pairs=pairs,mean_gains=av,seeds=500,
                     games=98000,bootstrap=BOOT,interpretation="Bounded quadratic optimum and fitted improvement, estimated on the same common walls. Endpoint fits are grid-limited."),
           f"Across six tables, the fitted improvement over zero was {av['rank']['mean']:.4f} placement and {av['saint3']['mean']:.3f} S3 points. Changing the settlement objective improved fitted S3 by {av['rule_saint3']['mean']:.3f} points versus the rank optimum.")


def matrix_fit(m):
    grand=m.mean(axis=(-1,-2),keepdims=True)
    row=m.mean(axis=-1,keepdims=True)-grand
    col=m.mean(axis=-2,keepdims=True)-grand
    res=m-grand-row-col
    s=(row[...,0]-col[...,0,:])/2
    single=grand+s[..., :,None]-s[...,None,:]
    flow=(m-np.swapaxes(m,-1,-2))/2
    potential=flow.mean(axis=-1)
    cyc=flow-potential[..., :,None]+potential[...,None,:]
    def ms(v):return np.mean(v*v,axis=(-1,-2))
    def share(a,b):
        return np.divide(a,b,out=np.zeros_like(a),where=b>1e-20)
    return row[...,0],-col[...,0,:],s,share(ms(res),ms(m-grand)),share(ms(m-single),ms(m-grand)),share(ms(cyc),ms(flow)),res


def d1_report():
    from arena import collect
    names=list(SPECS);n=len(names)
    values=np.empty((n,n,200,4))
    s3=np.empty_like(values)
    for i,a in enumerate(names):
        for j,b in enumerate(names):
            values[i,j],s3[i,j]=collect("D1",a,b,0.,200)
    M=2.5-values.mean((2,3))
    w=weights(200)
    boot=(w@(2.5-values.mean(3)).reshape(n*n,200).T).reshape(BOOT,n,n)
    at,df,s,nonadd,single,cycle,res=matrix_fit(M)
    _,_,bs,bna,bsi,bcy,bres=matrix_fit(boot)
    net=(M-M.T)/2
    bnet=(boot-np.swapaxes(boot,1,2))/2
    wins=boot==boot.max(axis=1,keepdims=True)
    prob=(wins/wins.sum(1,keepdims=True)).mean(0)
    order=np.argsort(s)
    # From random to it240 inclusive, even when another policy lies above it240.
    i0,i1=list(order).index(names.index("random")),list(order).index(names.index("it240"))
    ladder=order[min(i0,i1):max(i0,i1)+1]
    adj=[]
    for i,j in zip(ladder,ladder[1:]):
        bands=ci(bs[:,j]-bs[:,i])
        adj.append(dict(lower=names[i],higher=names[j],difference=float(s[j]-s[i]),ci95=bands,stable=bands[0]>0))
    # Simultaneous max-error band for all net pairwise edges; all three must exceed zero.
    edges=np.triu_indices(n,k=1)
    deviations=(bnet-net)[:,edges[0],edges[1]]
    se=deviations.std(0,ddof=1);se=np.maximum(se,1e-12)
    critical=np.quantile(np.max(np.abs(deviations/se),1),.95)
    margin=np.zeros_like(M);margin[edges]=se*critical;margin+=margin.T.copy()
    loops=[]
    for i,j,k in combinations(range(n),3):
        for a,b,c in ((i,j,k),(i,k,j)):
            if all(net[u,v]>margin[u,v] for u,v in ((a,b),(b,c),(c,a))):
                loops.append([names[a],names[b],names[c]])
    grand=values.mean()
    row=values.mean((1,2,3))-grand;col=values.mean((0,2,3))-grand
    wall=values.mean((0,1,3))-grand
    interact=values.mean((2,3))-grand-row[:,None]-col[None,:]
    total=values.var()
    var={"wall":float(np.mean(wall**2)/total),"self":float(np.mean(row**2)/total),
         "opponents":float(np.mean(col**2)/total),"self_x_opponents":float(np.mean(interact**2)/total)}
    var["residual"]=max(0.,1-sum(var.values()))
    wallet=values.mean((0,1));rot=wallet.mean(0)-grand
    wall_seat=wallet-grand-wall[:,None]-rot[None,:]
    noise=np.mean((bres-res)**2,axis=(1,2))/np.maximum(np.mean((M-M.mean())**2),1e-20)
    fig,ax=plt.subplots(figsize=(8,6.5));im=ax.imshow(M,cmap="RdBu",vmin=-abs(M).max(),vmax=abs(M).max())
    ax.set(xticks=range(n),yticks=range(n),xticklabels=names,yticklabels=names,xlabel="Three identical opponents",ylabel="Focal strategy")
    plt.setp(ax.get_xticklabels(),rotation=50,ha="right")
    ax.scatter(np.arange(n),np.argmax(M,axis=0),marker="*",s=75,color="#f8bf37",edgecolors="k",linewidths=.4)
    fig.colorbar(im,ax=ax,label="Placement advantage");fig.tight_layout();fig.savefig(OUT/"D1/matrix.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.5,3.5));ax.bar(list(var),[100*v for v in var.values()])
    ax.set_ylabel("Single-game placement variance (%)");fig.tight_layout();fig.savefig(OUT/"D1/variance.png",dpi=160);plt.close(fig)
    skill_span=float(np.ptp(s));steps=sum(x["stable"] for x in adj)
    result=dict(names=names,games=80000,seeds=200,bootstrap=BOOT,advantage=M.tolist(),
                average_saint3=s3.mean((2,3)).tolist(),best_probability=prob.tolist(),best_rows=[names[i] for i in M.argmax(0)],
                attack=at.tolist(),defense=df.tolist(),single_strength=s.tolist(),nonadditive=float(nonadd),nonadditive_ci=ci(bna),
                single_unexplained=float(single),single_unexplained_ci=ci(bsi),
                centered_noise_fraction=float(noise.mean()),noise_ci=ci(noise),
                hodge_cyclic=float(cycle),hodge_ci=ci(bcy),simultaneously_significant_triads=loops,
                ladder=adj,stable_steps=steps,strength_span=skill_span,
                random_to_it240_span=float(s[names.index("it240")]-s[names.index("random")]),
                variance=var,extra_seed_x_seat=float(np.mean(wall_seat**2)/total),seat_main=float(np.mean(rot**2)/total),
                interpretation="Hodge uses the antisymmetric part of directed 1v3 advantages. Luck coordinate is the seed main effect after balanced seat rotation; seed-by-seat and higher-order terms fall in the primary residual.")
    finish("D1",result,f"Two-score additive model explained {100*(1-nonadd):.2f}% of matrix variance; the centered wall-bootstrap residual noise fraction was {100*noise.mean():.2f}%. Found {steps} stable adjacent steps from random to it240.")


def d2_report():
    d=read(OUT/"D1/summary.json")
    # +/- 0.5 are two-player centered placement advantages; ties split equally.
    dice=np.sign(np.arange(1,7)[:,None]-np.arange(1,7)[None,:])*.5
    rps=np.array([[0,-1,1],[1,0,-1],[-1,1,0]],dtype=float)*.5
    dm=np.array([[dice.mean()]])
    rows=[dict(game="Riichi Mahjong",interaction=d["nonadditive"],cycle=d["hodge_cyclic"],steps=d["stable_steps"],
               span=d["strength_span"],wall=d["variance"]["wall"],source="D1, 200 common walls and four focal-seat rotations"),
          dict(game="High die",interaction=float(matrix_fit(dm)[3]),cycle=0.,steps=0,span=0.,
               wall=float(dice.ravel().var()/dice.var()),source="Exact enumeration of 36 equiprobable ordered die outcomes; one admissible strategy, ties split."),
          dict(game="Rock-paper-scissors",interaction=float(matrix_fit(rps)[3]),cycle=float(matrix_fit(rps)[5]),
               steps=0,span=float(np.ptp(matrix_fit(rps)[2])),wall=0.,source="Exact enumeration, 3 pure actions, all 9 ordered pairs; no random state.")]
    out=OUT/"D2";out.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(7.5,4))
    for row,(ox,oy) in zip(rows,[(8,8),(8,10),(-8,10)]):
        sc=ax.scatter(row["interaction"],row["steps"],c=[row["wall"]],cmap="viridis",vmin=0,vmax=1,s=120,edgecolors="black")
        ax.annotate(row["game"],(row["interaction"],row["steps"]),xytext=(ox,oy),textcoords="offset points",ha="right" if ox<0 else "left")
    ax.set(xlim=(-.07,1.07),ylim=(-.4,max(1,d["stable_steps"])+.6),xlabel="Nonadditive matrix variance fraction",ylabel="Resolved skill steps")
    fig.colorbar(sc,ax=ax,label="Seed main-effect fraction");fig.tight_layout();fig.savefig(out/"position.png",dpi=160);plt.close(fig)
    finish("D2",dict(rows=rows,definition="Zero matrix variance has no interaction by convention. No comparable D1-style coordinates assumed for chess, Go or poker."),
           "\n".join(["| Game | Interaction | Skill steps | Seed share | Source |","|---|---:|---:|---:|---|"]+
                     [f"| {r['game']} | {r['interaction']:.4f} | {r['steps']} | {r['wall']:.4f} | {r['source']} |" for r in rows]))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage");stage=p.parse_args().stage
    if stage in ("A1","C2"): human_report(stage)
    else: {"A2":joint_fig,"C3":c3_report,"D1":d1_report,"D2":d2_report}[stage]()
