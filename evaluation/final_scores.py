"""Eşlenmiş karelerde tanımlayıcı ölçütler ve iz kümeleriyle bootstrap."""
from itertools import combinations
import numpy as np
import pandas as pd

from final_data import OUT,METHODS,BINS,TARGET,check
from ml_evaluate import metrics

REPS=1000
SEED=42


def groups(df):
    yield "all",df
    for name in BINS:
        yield name,df[df.speed_bin==name]
    yield "ge50",df[df.speed_px_s>=50]


def bootstrap(df,cohort,group,methods,rng):
    # Tekrar seçilen izde tüm kareler tekrar sayılır. Aynı çekiliş tüm yöntemlere uygulanır.
    cols=[m+"_error" for m in methods]
    tracks=df.groupby("track_id",sort=True)[cols]
    totals=tracks.sum().to_numpy()
    sizes=tracks.size().to_numpy()
    n=len(sizes)
    point=totals.sum(axis=0)/sizes.sum()
    if n>1:
        counts=rng.multinomial(n,np.full(n,1/n),size=REPS)
        draws=(counts@totals)/(counts@sizes)[:,None]
    for i,j in combinations(range(len(methods)),2):
        # Son yöntem eksi önceki yöntem. Hibrit her zaman ilk terimdir.
        low,high=np.quantile(draws[:,j]-draws[:,i],[.025,.975]) if n>1 else (None,None)
        yield dict(cohort=cohort,speed=group,n=len(df),tracks=n,first=methods[j],second=methods[i],
                   difference_px=point[j]-point[i],low95=low,high95=high,reps=REPS if n>1 else 0)


def summaries(df,part):
    stats,coverage,usage,ci=[],[],[],[]
    rng=np.random.default_rng(SEED)
    for speed,block in groups(df):
        for name in METHODS:
            ok=np.isfinite(block[[name+"_x",name+"_y"]].to_numpy()).all(axis=1)
            coverage.append(dict(speed=speed,model=name,n=len(block),tracks=block.track_id.nunique(),
                                 available=ok.sum(),fraction=ok.mean()))
        for route in ("lstm","lr_speed","lr_no_window","no_prediction"):
            b=block[block.route==route]
            usage.append(dict(speed=speed,route=route,n=len(b),tracks=b.track_id.nunique(),
                              share=len(b)/len(block) if len(block) else None))
    for cohort in ("A","B"):
        frame=df[df.window_ok] if cohort=="A" else df
        methods=[m for m in METHODS if cohort=="A" or m!="lstm"]
        for group,g in groups(frame):
            if g.empty:
                continue
            target=g[TARGET].to_numpy()
            for m in methods:
                p=g[[m+"_x",m+"_y"]].to_numpy()
                check(np.isfinite(p).all(),(cohort,group,m))
                measures=metrics(target,p)
                if len(g)<2:
                    measures["r2_x"]=measures["r2_y"]=np.nan
                stats.append(dict(cohort=cohort,speed=group,model=m,tracks=g.track_id.nunique(),**measures))
            if part=="test":
                ci.extend(bootstrap(g,cohort,group,methods,rng))
    for key,values in [("metrics",stats),("coverage",coverage),("routing",usage),("bootstrap",ci)]:
        if values:
            pd.DataFrame(values).to_csv(OUT/f"{part}_{key}.csv",index=False)
    df.to_csv(OUT/f"{part}_predictions.csv",index=False)
    print(pd.DataFrame(stats).query("speed in ['all','ge50']")[
        ["cohort","speed","model","n","tracks","mean_px","p95_px"]].to_string(index=False))
