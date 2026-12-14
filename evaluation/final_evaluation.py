"""İki ayrı komut. validate protokolü sabitler. test sabitlenmiş protokolü kullanır."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import platform
from time import perf_counter_ns

import numpy as np
import pandas as pd
import torch

from final_data import (ROOT,OUT,SPLITS,SOURCE,LOCK,SHA,OPTIONS,KEY,BINS,FEATURES,METHODS,RUN,
                        artifacts,apply,prepare,verify_lock,check,obj,digest)
from final_scores import summaries,SEED,REPS
from models.hybrid.adaptive import Adaptive,routes


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path,doc):
    with path.open("x",encoding="utf-8") as f:
        json.dump(doc,f,ensure_ascii=False,indent=2,allow_nan=False)


def sanity(threshold):
    x=np.ones((4,9))
    x[:,6:8]=[[0,0],[threshold,0],[1,1],[0,0]]
    x[3,1]=np.nan
    choices=routes(x,np.array([True,True,False,False]),threshold)
    check(list(choices)==["lstm","lr_speed","lr_no_window","no_prediction"],"routing")


def timing(data,threshold,models,net,cfg,out):
    """Hazır pencere üzerinde seçici ve yalnızca seçilen dal. Model yükleme dışarıda."""
    _,x,windows,ok,_=data
    records=[]
    for device in ("cuda","cpu"):
        engine=Adaptive(models["lr_delta"],net.to(device),cfg,threshold)
        check(engine.predict_one(np.full(9,np.nan))[1] is None,"invalid input")
        calls=[]
        for i in range(len(x)):
            calls.append((x[i],windows[i] if ok[i] else None))
        for row,window in calls[:20]:
            engine.predict_one(row,window)
        for i,(row,window) in enumerate(calls):
            t=perf_counter_ns()
            method,xy=engine.predict_one(row,window)
            elapsed=(perf_counter_ns()-t)/1e6
            check(method==out.route.iat[i],"routing mismatch")
            records.append(dict(device=device,frame_id=int(out.frame_id.iat[i]),route=method,
                                latency_ms=elapsed,pred_x=xy[0],pred_y=xy[1]))
    times=pd.DataFrame(records)
    times.to_csv(OUT/"latency_calls.csv",index=False)
    total=[]
    for device,block in times.groupby("device"):
        difference=np.abs(block[["pred_x","pred_y"]].to_numpy()-out[["hybrid_x","hybrid_y"]].to_numpy())
        check(difference.max()<.01,"single / batch mismatch")
        for route in ["all","lstm","lr_speed","lr_no_window"]:
            v=block if route=="all" else block[block.route==route]
            total.append(dict(lstm_device=device,lr_device="cpu",route=route,n=len(v),
                              mean_ms=v.latency_ms.mean(),median_ms=v.latency_ms.median(),
                              p95_ms=np.quantile(v.latency_ms,.95,method="inverted_cdf"),
                              max_abs_diff_px=difference.max()))
    pd.DataFrame(total).to_csv(OUT/"latency.csv",index=False)


def validate():
    check(not LOCK.exists() and not SHA.exists() and not (OUT/"test_opened.json").exists(),
          "Dondurulmuş seçim korunuyor")
    OUT.mkdir(exist_ok=True,parents=True)
    models,net,cfg,paths=artifacts()
    data=prepare("validation",models,net,cfg)
    options=[]
    for threshold in OPTIONS:
        sanity(threshold)
        frame=apply(data,threshold)
        errors=frame.hybrid_error
        check(np.isfinite(errors).all() and len(errors)==3159,"validation")
        fast=errors[frame.speed_px_s>=50]
        options.append(dict(threshold=threshold,n=len(frame),mean_px=errors.mean(),
            p95_px=np.quantile(errors,.95,method="inverted_cdf"),coverage=errors.notna().mean(),
            ge50_n=len(fast),ge50_mean_px=fast.mean(),ge50_p95_px=np.quantile(fast,.95,method="inverted_cdf"),
            **frame.route.value_counts().to_dict()))
    scores=pd.DataFrame(options)
    print(scores.to_string(index=False))
    scores.to_csv(OUT/"thresholds.csv",index=False)
    threshold=min(options,key=lambda z:(z["mean_px"],z["threshold"]))["threshold"]
    out=apply(data,threshold)
    summaries(out,"validation")
    timing(data,threshold,models,net,cfg,out)
    net.to("cuda")
    scaler=models["lr_delta"]["estimator"][0]
    meta=ROOT/"datasets/natural"/RUN/out.session_id.iat[0]/"metadata.json"
    paths.extend([meta,ROOT/"models/hybrid/adaptive.py",ROOT/"models/deep_learning/network.py",
                  ROOT/"models/machine_learning/train.py",OUT/"thresholds.csv"])
    paths.extend(ROOT/"evaluation"/p for p in ["final_data.py","final_scores.py","final_evaluation.py",
                                                "ml_evaluate.py","ml_data.py"])
    protocol=dict(frozen_at_utc=now(),recording_run_id=RUN,test_evaluated=False,features=FEATURES,
        sha256={p.relative_to(ROOT).as_posix():digest(p) for p in paths},
        source_sha256=obj(SPLITS/"manifest.json")["source_sha256"],
        environment=dict(python=platform.python_version(),platform=platform.platform(),threads=1,
                         packages={k:version(k) for k in ("torch","numpy","pandas","scikit-learn","joblib")}),
        models=dict(position="face(t)",velocity_lk="face(t)+0.1*LK_velocity(t)",
            velocity_yunet="oldest valid same-track single face in previous 640 ms, stored past ID",
            kalman="recorded kf_future_x/y",collector=obj(meta)["algorithms"],lstm=cfg,
            lr_delta=dict(settings=models["lr_delta"]["settings"],mean=scaler.mean_.tolist(),
                          scale=scaler.scale_.tolist(),var=scaler.var_.tolist()),
            rf_delta_5=dict(settings=models["rf_delta_5"]["settings"],scaled=False),
            hybrid=dict(threshold_px_s=threshold,candidates=OPTIONS,
                        speed="hypot(current velocity_x, current velocity_y)",
                        rule="valid 5-frame window and speed < threshold => LSTM, else valid LR => LR, else no prediction",
                        objective="validation 3159 mean Euclidean error in pixels, tie => lower threshold")),
        rules=dict(test_ids="Aşama 11 test_common.csv",test_n=6514,guard_ns=10**9,horizon_ns=100000000,
            max_anchor_ns=80000000,max_step_ns=150000000,window=5,window_includes_current=True,
            window_rule="consecutive finite nine-feature single faces, same active track and split, no fill",
            A=METHODS,B=[m for m in METHODS if m!="lstm"],A_filter="window_ok",B_filter="all",
            speed_bins=BINS,lower_inclusive=True,high_speed_min=50,
            score="sample mean Euclidean error; median; nearest-rank P95; max; axis MAE RMSE R2",
            bootstrap=dict(unit="track_id",paired=True,statistic="frame-weighted difference of means",
                           repetitions=REPS,seed=SEED,percentiles=[2.5,97.5]),
            illustration="non-overlapping 12-frame consecutive same-track A blocks; fastest and closest to median speed on a different track"))
    write(LOCK,protocol)
    with SHA.open("x") as f:
        print(digest(LOCK),file=f)
    verify_lock()
    print("FROZEN",threshold,protocol["frozen_at_utc"],digest(LOCK))


def test():
    frozen=verify_lock()
    check(digest(SOURCE)==frozen["source_sha256"],"dataset hash")
    threshold=frozen["models"]["hybrid"]["threshold_px_s"]
    sanity(threshold)
    models,net,cfg,_=artifacts()
    opened=OUT/"test_opened.json"
    if not opened.exists():
        write(opened,dict(opened_at_utc=now(),frozen_sha256=digest(LOCK),
                          ids_sha256=digest(SPLITS/"test_common.csv"),assignment_sha256=digest(SPLITS/"assignment.csv")))
    receipt=obj(opened)
    check(receipt["frozen_sha256"]==digest(LOCK) and receipt["ids_sha256"]==digest(SPLITS/"test_common.csv")
          and receipt["assignment_sha256"]==digest(SPLITS/"assignment.csv"),"test identity")
    data=prepare("test",models,net,cfg)
    out=apply(data,threshold)
    check(len(out)==6514 and out[KEY].duplicated().sum()==0,"test count")
    check((out.loc[out.speed_px_s>=50,"selected_model"]=="lr_delta").all(),"high speed route")
    summaries(out,"test")
    verify_lock()
    print("TEST",receipt,"threshold",threshold,"LSTM",out.window_ok.sum(),out.route.value_counts().to_dict())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("validate","test"))
    args=p.parse_args()
    if args.phase=="validate":
        validate()
    else:
        test()
