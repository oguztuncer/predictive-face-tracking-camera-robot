"""Ortak örneklerin makine öğrenmesi ve dört referans için eşlenmiş değerlendirmesi."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from ml_data import (RESULT, BASE, SIZES, BASELINES, BINS, KEY, TARGET, FEATURES,
                     check, read, load, digest, SPLITS)


def metrics(y,pred):
    valid=np.isfinite(pred).all(axis=1)
    check(valid.all() and len(y)>0,"Eksik ortak tahmin")
    diff=pred-y
    e=np.linalg.norm(diff,axis=1)
    mae=np.abs(diff).mean(axis=0)
    rmse=np.sqrt(np.square(diff).mean(axis=0))
    r2=r2_score(y,pred,multioutput="raw_values")
    return dict(n=len(y),available=int(valid.sum()),availability=valid.mean(),
                mae_x=mae[0],mae_y=mae[1],rmse_x=rmse[0],rmse_y=rmse[1],
                r2_x=r2[0],r2_y=r2[1],mean_px=e.mean(),median_px=np.median(e),
                p95_px=np.quantile(e,.95,method="inverted_cdf"),max_px=e.max())


def evaluate(part,rows,predictions,report):
    check(part in SIZES and len(rows)==SIZES[part],part)
    y=rows[TARGET].to_numpy()
    sp=rows.speed_px_s.to_numpy()
    for group in ["all",*BINS,"ge50"]:
        mask=(sp>=50 if group=="ge50" else np.ones(len(sp),bool) if group=="all"
              else rows.speed_bin.to_numpy()==group)
        base=metrics(y[mask],predictions["velocity_lk"][mask])
        for name,p in predictions.items():
            values=metrics(y[mask],p[mask])
            for m in ["mean_px","p95_px"]:
                values[m+"_vs_lk_pct"]=100*(values[m]/base[m]-1)
            report.append(dict(part=part,speed=group,model=name,**values))


def main():
    data,refs,hashes=load()
    cfg=json.loads((RESULT/"experiment.json").read_bytes())
    check(cfg["split_sha256"]==digest(SPLITS/"manifest.json") and cfg["inputs"]==FEATURES,"split")
    report=[]
    names=BASELINES+["lr_direct","lr_delta",cfg["best_direct"],cfg["best_delta"],"rf_weighted"]
    for part in SIZES:
        rows=data[part]
        check(hashes[part]==cfg[part+"_ids"],"frozen IDs")
        with np.load(RESULT/(part+"_ml.npz"),allow_pickle=False) as pred:
            np.testing.assert_array_equal(pred["frame_id"],rows.frame_id)
            values={**refs[part],**{r["model"]:pred[r["model"]] for r in cfg["models"]}}
        evaluate(part,rows,values,report)
        if part=="validation":
            details=rows[KEY+["speed_px_s","speed_bin"]+FEATURES+TARGET].copy()
            for name in names:
                p=values[name]
                details[name+"_x"],details[name+"_y"]=p.T
                details[name+"_error"]=np.linalg.norm(p-rows[TARGET].to_numpy(),axis=1)
            details.to_csv(RESULT/"validation_predictions.csv",index=False)
            high=[]
            for name in names:
                top=details.nlargest(20,name+"_error").copy()
                top.insert(0,"model",name)
                top.insert(1,"rank",range(1,21))
                top.insert(2,"error_px",top[name+"_error"])
                high.append(top[["model","rank","error_px",*KEY,"speed_px_s",
                                 "yunet_confidence","run_dt_ms","velocity_x","velocity_y"]])
            pd.concat(high).to_csv(RESULT/"high_errors.csv",index=False)
    m=pd.DataFrame(report)
    for part in SIZES:
        all_rows=m[(m.part==part)&(m.speed=="all")].set_index("model")
        for r in cfg["models"]:
            for metric in ["mean_px","p95_px"]:
                np.testing.assert_allclose(all_rows.loc[r["model"],metric],r[part+"_"+metric],atol=1e-9)
        old=read(BASE/"metrics.csv")
        old=old[(old.part==part)&(old.speed=="all")].set_index("method")
        cols=["mean_px","median_px","p95_px","max_px","mae_x","mae_y","rmse_x","rmse_y","r2_x","r2_y"]
        np.testing.assert_allclose(all_rows.loc[BASELINES,cols],old.loc[BASELINES,cols],atol=1e-8,rtol=0)
    m.to_csv(RESULT/"metrics_all.csv",index=False)
    compare=m[(m.speed=="all")&(m.part=="validation")].set_index("model").loc[names].copy()
    train=m[(m.speed=="all")&(m.part=="training")].set_index("model")
    fast=m[(m.speed=="ge50")&(m.part=="validation")].set_index("model")
    compare["train_mean_px"]=train.mean_px
    compare["gap_px"]=compare.mean_px-compare.train_mean_px
    compare["fast_n"]=fast.n
    compare["fast_mean_px"]=fast.mean_px
    compare["fast_p95_px"]=fast.p95_px
    compare.to_csv(RESULT/"comparison.csv")
    speed=m[(m.part=="validation")&m.speed.isin(BINS)&m.model.isin(names)]
    speed.pivot(index=["speed","n"],columns="model",values="mean_px").reindex(
        BINS,level="speed")[names].to_csv(RESULT/"validation_by_speed.csv")
    print(compare[["train_mean_px","mean_px","p95_px","mean_px_vs_lk_pct","fast_mean_px"]].round(5))
    print("PASS common IDs, 4 references, model scores. No test evaluation.")


if __name__=="__main__":
    main()
