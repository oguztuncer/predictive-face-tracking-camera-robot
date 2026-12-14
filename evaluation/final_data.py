"""Aşama 11 kimlikleriyle sabit model tahminleri. Test yalnızca kilit doğrulanınca okunur."""
from pathlib import Path
import json
import sys
import joblib
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation.ml_data import (BASELINES,FEATURES,KEY,RUN,TARGET,BINS,WEIGHTS,RESULT as ML,
                                SPLITS,SOURCE,check,read,digest)
from models.deep_learning.network import restore,predict
from models.machine_learning.train import predict as regression
from models.hybrid.adaptive import combine

OUT=ROOT/"results/final_evaluation"
DL=ROOT/"models/deep_learning/artifacts"
STATE="lstm_w5_h32"
LOCK=OUT/"frozen_protocol.json"
SHA=OUT/"frozen_protocol.sha256"
METHODS=BASELINES+["lr_delta","rf_delta_5","lstm","hybrid"]
OPTIONS=(5,10,25,50)


def obj(path):
    return json.loads(path.read_bytes())


def verify_lock():
    check(LOCK.exists() and SHA.exists() and digest(LOCK)==SHA.read_text().strip(),"protocol")
    frozen=obj(LOCK)
    for name,expected in frozen["sha256"].items():
        check(digest(ROOT/name)==expected,"hash: "+name)
    return frozen


def artifacts():
    torch.set_num_threads(1)
    old=obj(ML/"experiment.json")
    split=obj(SPLITS/"manifest.json")
    check(old["inputs"]==FEATURES and old["best_delta"]=="rf_delta_5","ML config")
    check(old["source_sha256"]==split["source_sha256"] and
          old["split_sha256"]==digest(SPLITS/"manifest.json"),"split integrity")
    check(split["selected_window_ms"]==640 and split["guard_each_side_ns"]==10**9,"split")
    paths=[SPLITS/"manifest.json",SPLITS/"validation_common.csv",ML/"experiment.json",
           DL/(STATE+".pt"),DL/(STATE+".json")]
    models={}
    for name in ("lr_delta","rf_delta_5"):
        path=WEIGHTS/(name+".joblib")
        info=next(r for r in old["models"] if r["model"]==name)
        check(digest(path)==info["sha256"],name)
        model=joblib.load(path)
        check(model["approach"]=="delta" and model["inputs"]==FEATURES,name)
        models[name]=model
        paths.append(path)
    check(digest(DL/(STATE+".pt"))==obj(DL/(STATE+".json"))["state_sha256"],"LSTM")
    # Aşama 13'teki değerlendirme aygıtı ile aynı sayısal yol.
    net,cfg=restore(DL,STATE,"cuda")
    check(cfg["inputs"]==FEATURES and cfg["window"]==5 and cfg["horizon_ms"]==100,"sequence")
    return models,net,cfg,paths


def prepare(part,models,net,cfg):
    """Çıktı satırlarını hedeflerden bağımsız geçmiş pencereleriyle eşleştir."""
    check(part in ("validation","test"),part)
    if part=="test":
        verify_lock()
    split=obj(SPLITS/"manifest.json")
    a,b=split["cuts_ns"]
    guard=split["guard_each_side_ns"]
    lo,hi=(a+guard,b-guard) if part=="validation" else (b+guard,split["end_ns"])
    n=76500 if part=="validation" else 90000
    keys=read(SPLITS/(part+"_common.csv"))
    extra=["left_frame_id","right_frame_id","target_time_ns","face_count","tracking_state",
           "detection_status","image_width","image_height","kf_horizon_ms","kf_future_x","kf_future_y"]
    types={"track_id":"Int64","timestamp_ns":"int64"}
    d=read(SOURCE,nrows=n,dtype=types,usecols=KEY+FEATURES+TARGET+extra)
    assignment=read(SPLITS/"assignment.csv",nrows=n,dtype=types)
    check(len(d)==n and assignment[KEY].equals(d[KEY]) and (d.recording_run_id==RUN).all(),"identity")
    ids=np.flatnonzero(((assignment.part==part)&(assignment.common==1)).to_numpy())
    check(len(ids)==len(keys)==(3159 if part=="validation" else 6514),"size")
    for k in KEY+["left_frame_id","right_frame_id"]:
        check(np.array_equal(d[k].to_numpy()[ids],keys[k].to_numpy()),k)
    fid=d.frame_id.to_numpy()
    ns=d.timestamp_ns.to_numpy()
    track=d.track_id.to_numpy(dtype=np.int64,na_value=-1)
    check((np.diff(fid)==1).all() and (np.diff(ns)>0).all(),"order")
    check(((ns[ids]>=lo)&(ns[ids]<hi)).all(),"guard")
    active=((track>0)&(ns>=lo)&(ns<hi)&(assignment.part==part).to_numpy()
            &~assignment.exclusion.isin(["buffer","carried_state"]).to_numpy()
            &d.tracking_state.isin(["DETECTED","FLOW_TRACKED"]).to_numpy()
            &(d.face_count<=1).to_numpy()&(d.detection_status!="AMBIGUOUS").to_numpy())
    continuous=(active[1:]&active[:-1]&(np.diff(track)==0)&(np.diff(ns)<=150_000_000)
                &(np.diff(d.image_width)==0)&(np.diff(d.image_height)==0))
    block=np.cumsum(np.r_[True,~continuous])
    past=keys.yunet_past_id.to_numpy()-fid[0]
    start=keys.history_start_id.to_numpy()-fid[0]
    left=keys.left_frame_id.to_numpy()-fid[0]
    right=keys.right_frame_id.to_numpy()-fid[0]
    check(((0<=start)&(start<=past)&(past<ids)&(ids<left)&(left<=right)&(right<n)).all(),"bounds")
    check((block[start]==block[right]).all() and (ns[ids]-ns[past]<=640_000_000).all(),"track")
    single=(d.face_count==1).to_numpy()&(d.detection_status=="DETECTED").to_numpy()
    check(single[np.r_[ids,past,left,right]].all(),"single YuNet")
    t=ns[ids]+100_000_000
    check(((ns[left]<=t)&(t<=ns[right])&(ns[right]-ns[left]<=80_000_000)).all()
          and np.array_equal(t,d.target_time_ns.to_numpy()[ids]),"horizon")
    x=d[FEATURES].to_numpy(dtype=np.float64)
    current=x[ids]
    check(np.isfinite(current).all(),"common features")
    np.testing.assert_allclose((ns[ids]-ns[ids-1])/1e6,current[:,0],atol=1e-6,rtol=0)
    xy=current[:,1:3]
    v=current[:,6:8]
    speed=np.hypot(v[:,0],v[:,1])
    check(np.array_equal(np.array(BINS)[np.searchsorted([5,10,25,50,100],speed,side="right")],
                         keys.speed_bin.to_numpy()),"bins")
    index=ids[:,None]+np.arange(-4,1)
    good=active&single&np.isfinite(x).all(axis=1)
    ready=((block[index[:,0]]==block[ids])&good[index].all(axis=1)&(ns[ids]-ns[index[:,0]]<=guard))
    windows=x[index]
    check((d.kf_horizon_ms.to_numpy()[ids]==100).all(),"KF")
    preds=dict(position=xy,velocity_lk=xy+.1*v,
               velocity_yunet=xy+(xy-x[past,1:3])*(1e8/(ns[ids]-ns[past]))[:,None],
               kalman=d[["kf_future_x","kf_future_y"]].to_numpy()[ids])
    for name,model in models.items():
        preds[name]=regression(model,current)
    preds["lstm"]=np.full_like(xy,np.nan)
    preds["lstm"][ready]=predict(net,cfg,windows[ready])
    # Hedef burada yalnızca değerlendirme ve bütünlük denetimi için alınır.
    y=d[TARGET].to_numpy()[ids]
    w=(t-ns[left])/np.maximum(ns[right]-ns[left],1)
    np.testing.assert_allclose(x[left,1:3]+w[:,None]*(x[right,1:3]-x[left,1:3]),y,atol=1e-8,rtol=0)
    if part=="validation":
        prior=read(ML/"validation_predictions.csv")
        seq=read(ROOT/"results/deep_learning/selected_predictions.csv")
        check(prior[KEY].equals(keys[KEY]) and np.array_equal(seq.frame_id,fid[ids[ready]]),"history mask")
        for name,p in preds.items():
            recorded=seq if name=="lstm" else prior
            np.testing.assert_allclose(p[ready] if name=="lstm" else p,
                                       recorded[[name+"_x",name+"_y"]],atol=1e-4,rtol=0)
    samples=keys[KEY+["speed_bin"]].copy()
    samples["speed_px_s"]=speed
    samples["window_ok"]=ready
    samples[TARGET]=y
    return samples,current,windows,ready,preds


def apply(data,threshold):
    samples,current,windows,ready,preds=data
    reason,hybrid=combine(current,ready,preds["lr_delta"],preds["lstm"],threshold)
    out=samples.copy()
    out["route"]=reason
    out["selected_model"]=np.select([reason=="lstm",reason=="no_prediction"],
                                    ["lstm","none"],default="lr_delta")
    y=samples[TARGET].to_numpy()
    for name,p in {**preds,"hybrid":hybrid}.items():
        out[[name+"_x",name+"_y"]]=p
        out[name+"_error"]=np.linalg.norm(p-y,axis=1)
    return out
