"""Ayrım, ortak örnek, nedensellik ve ölçütler için kısa kontroller."""
import csv
from math import dist, isclose, sqrt
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from evaluation.baselines import axis, calculate
from evaluation.chronology import (PARTS, DEVELOP, RESULTS, SPLITS, SECOND, load_split)
from models.baseline.reference import Observation, METHODS, forecasts
from preprocessing.targets import read_json, require, dump


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f)


def check():
    # Bilinen örnek, iki hız yöntemi aynı sonucu vermeli.
    prior=Observation(0,(2.,3.),None,None)
    now=Observation(200_000_000,(4.,2.),(10.,-5.),(5.2,1.4))
    pred=forecasts(now,prior,640)
    require(pred["position"]==(4.,2.) and pred["velocity_yunet"]==pred["velocity_lk"]==(5.,1.5)
            and pred["kalman"]==now.kalman_future,"reference formulas")
    require(axis([0.,2.],[0.,1.])==(.5,sqrt(.5),.5),"MAE RMSE R2")
    try:
        calculate("test",[],{},640)
    except ValueError:
        pass
    else:
        raise AssertionError("test gate")
    rows,meta=load_split()
    manifest=read_json(SPLITS/"manifest.json")
    require(manifest["source_sha256"]==meta["source_sha256"],"source hash")
    guard=manifest["guard_each_side_ns"]
    w=manifest["selected_window_ms"]
    require(guard>=max(SECOND,w*1_000_000),"guard")
    borders=[meta["start_ns"],*meta["cuts_ns"],meta["end_ns"]]
    groups={}
    for i,part in enumerate(PARTS):
        low=borders[i]+(guard if i else 0)
        high=borders[i+1]-(guard if i<2 else 0)
        ids=[]
        for rec in read(SPLITS/(part+"_common.csv")):
            r=rows[int(rec["frame_id"])]
            require(tuple(str(x) for x in r.key)==tuple(list(rec.values())[:5]),"identity")
            start,p,left,right=[rows[int(rec[k])] for k in
                               ("history_start_id","yunet_past_id","left_frame_id","right_frame_id")]
            require(low<=start.ns<=p.ns<r.ns<left.ns<=r.ns+100_000_000<=right.ns<high,r.fid)
            require(p.single and left.single and right.single and r.ns-p.ns<=w*1_000_000
                    and all(q.track==r.track and q.part==part and q.start==start.fid
                            for q in (start,p,r,left,right)),r.fid)
            if part=="test":
                require(r.obs is None and r.target is None,r.fid)
            ids.append(r.fid)
        require(ids==sorted(set(ids)) and len(ids)==manifest["counts"][part]["common"],part)
        groups[part]=set(ids)
    require(len(set.union(*groups.values()))==sum(map(len,groups.values())),"overlap")
    all_metrics=list(read(RESULTS/"metrics.csv"))
    require({s["part"] for s in all_metrics}==set(DEVELOP),"score sets")
    for part in DEVELOP:
        seen={m:set() for m in METHODS}
        sums=dict.fromkeys(METHODS,0.)
        for rec in read(RESULTS/(part+"_predictions.csv")):
            m,fid=rec["method"],int(rec["frame_id"])
            require(fid in groups[part] and fid not in seen[m],fid)
            seen[m].add(fid)
            r=rows[fid]
            errors=dist(r.target,(float(rec["pred_x"]),float(rec["pred_y"])))
            require(isclose(errors,float(rec["error_px"]),abs_tol=1e-10),fid)
            sums[m]+=errors
        for m in METHODS:
            require(seen[m]==groups[part],m)
            s=next(z for z in all_metrics if z["part"]==part and z["method"]==m and z["speed"]=="all")
            require(isclose(sums[m]/len(seen[m]),float(s["mean_px"])),m)
    report=dict(common_ids={p:len(ids) for p,ids in groups.items()},scored=list(DEVELOP),
                test_scored=False,checks="passed")
    dump(RESULTS/"checks.json",report)
    print(report)


if __name__=="__main__":
    check()
