"""Dondurulmuş referans ve ML modelleriyle eşleştirilmiş doğrulama."""
import json
from time import perf_counter_ns

import joblib
import numpy as np
import pandas as pd
import torch

from lstm_data import (Sequences,RESULT,ML,MODELS,KEY,TARGET,BINS,FEATURES,ROOT,
                       check,read,digest,write_json)
from ml_evaluate import metrics
from models.deep_learning.network import restore,predict
from models.machine_learning.train import predict as predict_ml

MAIN=["position","velocity_lk","velocity_yunet","kalman","lr_delta","rf_delta_5","lstm"]


def classical(data):
    """Sadece dondurulmuş doğrulama kimlikleri. Filtre yeniden çalıştırılmaz."""
    keys=data.keys["validation"]
    end=data.ends["validation"]
    current=data.df.iloc[end].reset_index(drop=True)
    old=read(ML/"validation_predictions.csv")
    conf=json.loads((ML/"experiment.json").read_bytes())
    check(conf["validation_ids"]==data.hashes["validation"] and conf["best_delta"]=="rf_delta_5","IDs")
    check(old[KEY].equals(keys[KEY]),"validation IDs")
    np.testing.assert_allclose(current[TARGET],old[TARGET],atol=1e-9,rtol=0)
    past=keys.yunet_past_id.to_numpy()-data.fid[0]
    gap=data.ns[end]-data.ns[past]
    check(((gap>0)&(gap<=data.manifest["selected_window_ms"]*1_000_000)&
           (data.block[end]==data.block[past])).all(),"YuNet history")
    face=data.x[end,1:3]
    predictions=dict(position=face,velocity_lk=face+0.1*data.x[end,6:8],
        velocity_yunet=face+(face-data.x[past,1:3])*(1e8/gap[:,None]),
        kalman=current[["kf_future_x","kf_future_y"]].to_numpy())
    for rec in conf["models"]:
        name=rec["model"]
        path=ROOT/"models/machine_learning/artifacts"/(name+".joblib")
        check(digest(path)==rec["sha256"],name)
        artifact=joblib.load(path)
        check(artifact["inputs"]==FEATURES,name)
        predictions[name]=predict_ml(artifact,data.x[end])
    for name,p in predictions.items():
        if name+"_x" in old:
            np.testing.assert_allclose(p,old[[name+"_x",name+"_y"]],atol=1e-7,rtol=0)
    return predictions


def benchmark(model,cfg,x,device):
    """Tek pencere, normalizasyon + predict + piksel dönüşümü. GPU çıktısı CPU'ya gelir."""
    model.to(device).eval()
    for _ in range(10):
        predict(model,cfg,x[:1])
    times=[]
    for i in np.linspace(0,len(x)-1,128,dtype=int):
        one=x[i:i+1]
        start=perf_counter_ns()
        predict(model,cfg,one)
        times.append((perf_counter_ns()-start)/1e6)
    return dict(device=device,calls=len(times),mean_ms=float(np.mean(times)),
                median_ms=float(np.median(times)),p95_ms=float(np.quantile(times,.95,method="inverted_cdf")))


def evaluate(data,window,model,cfg,baseline,common):
    mask=data.masks["validation"]["common" if common else window]
    cohort="common" if common else "selected"
    x,delta=data.arrays("validation",window,common)
    ids=data.indices("validation",window,common)
    frame=data.keys["validation"].loc[mask,KEY+["speed_bin"]].reset_index(drop=True)
    np.testing.assert_array_equal(frame.frame_id,data.fid[ids[:,-1]])
    y=delta+x[:,-1,1:3]
    frame[TARGET]=y
    frame["speed_px_s"]=np.hypot(x[:,-1,6],x[:,-1,7])
    frame["first_frame_id"]=data.fid[ids[:,0]]
    frame["span_ms"]=(data.ns[ids[:,-1]]-data.ns[ids[:,0]])/1e6
    preds={k:v[mask] for k,v in baseline.items()}
    preds["lstm"]=predict(model,cfg,x)
    for name in MAIN:
        frame[[name+"_x",name+"_y"]]=preds[name]
        frame[name+"_error"]=np.linalg.norm(y-preds[name],axis=1)
    frame.to_csv(RESULT/(cohort+"_predictions.csv"),index=False)
    rows=[]
    for group in ["all",*BINS,"ge50"]:
        if group=="ge50":
            keep=frame.speed_px_s.to_numpy()>=50
        elif group=="all":
            keep=np.ones(len(frame),dtype=bool)
        else:
            keep=frame.speed_bin.to_numpy()==group
        if not keep.any():
            continue
        for name,p in preds.items():
            values=metrics(y[keep],p[keep])
            if keep.sum()==1:
                values["r2_x"]=values["r2_y"]=np.nan
            rows.append(dict(cohort=cohort,speed=group,model=name,**values))
    return rows


def main():
    data=Sequences()
    cfg0=json.loads((RESULT/"selection.json").read_bytes())
    check(cfg0["split_hashes"]==data.hashes and not cfg0["test_scored"],"split")
    name=cfg0["selected"]
    device=cfg0["environment"]["device"]
    model,cfg=restore(MODELS,name,device)
    check(cfg["state_sha256"]==digest(MODELS/(name+".pt")),"checkpoint")
    w=cfg["window"]
    baseline=classical(data)
    rows=[]
    for common in (True,False):
        rows+=evaluate(data,w,model,cfg,baseline,common)
    report=pd.DataFrame(rows)
    report.to_csv(RESULT/"metrics_all.csv",index=False)
    short=report[report.model.isin(MAIN)]
    short.to_csv(RESULT/"comparison.csv",index=False)
    print(short[short.speed.isin(["all","ge50"])][["cohort","speed","model","n","mean_px","p95_px"]].to_string(index=False))
    common=short.query("cohort=='common' and model=='lstm' and speed=='all'").iloc[0]
    check(abs(common.mean_px-cfg["selection_mean_px"])<1e-5,"checkpoint score")
    pred=read(RESULT/"selected_predictions.csv")
    pred.nlargest(20,"lstm_error").to_csv(RESULT/"high_errors.csv",index=False)
    val_x=data.arrays("validation",w)[0]
    timings=[]
    if device=="cuda":
        timings.append(benchmark(model,cfg,val_x,device))
    torch.set_num_threads(1)
    timings.append(benchmark(model,cfg,val_x,"cpu"))
    np.testing.assert_allclose(predict(model,cfg,val_x[:16]),pred[["lstm_x","lstm_y"]].to_numpy()[:16],
                               atol=1e-4,rtol=0)
    timing=dict(platform=cfg["environment"]["platform"],bytes=cfg["bytes"],timings=timings)
    print(timing)
    write_json(RESULT/"windows_inference.json",timing)


if __name__=="__main__":
    main()
