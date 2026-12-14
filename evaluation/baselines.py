"""Yalnızca eğitim ve doğrulama için ortak örnekli 100 ms referans deneyi."""
from math import ceil, dist, fsum, sqrt
from pathlib import Path
from statistics import median
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"analysis")]
from evaluation.chronology import (BINS, DEVELOP, RESULTS, KEYS, load_split, export_split)
from models.baseline.reference import METHODS, WINDOWS_MS, forecasts, yunet_forecast
from preprocessing.targets import table,require


def mean(values):
    return fsum(values)/len(values)


def tune(dev,rows):
    # Tüm pencere uzunluklarını AYNI kökenlerde karşılaştır.
    scores={}
    summary=[]
    for part in DEVELOP:
        pool=[r for r in dev[part] if all(r.common(w) for w in WINDOWS_MS)]
        require(pool and all(r.part==part for r in pool),part)
        for w in WINDOWS_MS:
            errors=[dist(r.target,yunet_forecast(r.obs,rows[r.past[w]].obs,w)) for r in pool]
            scores[part,w]=mean(errors)
            summary.append((part,w,len(pool),scores[part,w],median(errors)))
    table(RESULTS/"window_selection.csv",["part","window_ms","n","mean_px","median_px"],summary)
    return min(WINDOWS_MS,key=lambda w:(scores["validation",w],w))


def axis(y,p):
    residual=[x-t for t,x in zip(y,p,strict=True)]
    center=mean(y)
    ss=fsum(v*v for v in residual)
    total=fsum((v-center)**2 for v in y)
    return mean(list(map(abs,residual))),sqrt(ss/len(y)),1-ss/total if total else None


METRICS=["mae_x","mae_y","rmse_x","rmse_y","r2_x","r2_y","mean_px","median_px","p95_px","max_px"]


def metrics(samples,method):
    if not samples:
        return {name:None for name in METRICS}
    errors=sorted(dist(r.target,p[method]) for r,p in samples)
    axes=[axis([r.target[k] for r,_ in samples],[p[method][k] for _,p in samples]) for k in (0,1)]
    scores=[v for pair in zip(*axes) for v in pair]
    scores.extend([mean(errors),median(errors),errors[ceil(.95*len(errors))-1],errors[-1]])
    return dict(zip(METRICS,scores,strict=True))


def calculate(part,safe,rows,window):
    require(part in DEVELOP and all(r.part==part and r.eligible and r.target for r in safe),"closed split")
    samples=[(r,forecasts(r.obs,rows[r.past[window]].obs,window))
             for r in safe if r.common(window)]
    results=[]
    for group in ("all",*BINS,"missing"):
        sub=samples if group=="all" else [(r,p) for r,p in samples if r.bin==group]
        denom=safe if group=="all" else [r for r in safe if r.bin==group]
        for i,method in enumerate(METHODS):
            count=sum(r.availability(window)[i] for r in denom)
            results.append(dict(part=part,speed=group,method=method,safe_labels=len(denom),
                                available=count,availability=count/len(denom) if denom else None,
                                common_n=len(sub),**metrics(sub,method)))
    return samples,results


def details(part,samples):
    require(part in DEVELOP and all(r.part==part for r,_ in samples),"closed split")
    columns=KEYS+["speed_px_s","speed_bin","target_x","target_y","method","pred_x","pred_y","error_px"]
    def record(r,p,m):
        return (*r.key,r.speed,r.bin,*r.target,m,*p[m],dist(p[m],r.target))
    table(RESULTS/(part+"_predictions.csv"),columns,
          (record(r,p,m) for r,p in samples for m in METHODS))
    if part=="validation":
        tail=[]
        for m in METHODS:
            top=sorted(samples,key=lambda s:dist(s[0].target,s[1][m]),reverse=True)[:20]
            for rank,(r,p) in enumerate(top,1):
                tail.append((rank,*record(r,p,m),*r.obs.face,*r.obs.velocity,r.right-r.left))
        table(RESULTS/"high_errors.csv",["rank",*columns,"face_x","face_y","vx","vy","anchor_frame_gap"],tail)


def main():
    RESULTS.mkdir(exist_ok=True,parents=True)
    rows,manifest=load_split()
    dev={part:[r for r in rows.values() if r.part==part and r.eligible] for part in DEVELOP}
    window=tune(dev,rows)
    export_split(rows,manifest,window)
    print("Selected ms",window,manifest["counts"])
    report=[]
    for part in DEVELOP:
        samples,results=calculate(part,dev[part],rows,window)
        require(len(samples)==manifest["counts"][part]["common"],part)
        details(part,samples)
        report.extend(results)
    table(RESULTS/"metrics.csv",list(report[0]),(v.values() for v in report))
    if "--tables-only" not in sys.argv:
        from baseline_figures import render
        render(samples,[v for v in report if v["part"]=="validation"])


if __name__=="__main__":
    main()
