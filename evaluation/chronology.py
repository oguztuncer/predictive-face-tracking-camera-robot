"""Tek deneyde kronolojik ayırma. Test koordinatları ve tahminleri bellekte tutulmaz."""
from bisect import bisect_left, bisect_right
from collections import Counter
import csv
from dataclasses import dataclass, field
from hashlib import sha256
from math import hypot, isfinite

from preprocessing.targets import (RUN, RAW, ROOT, OUT, MAX_STEP, MAX_SPAN, HORIZON,
                                   read_json, require, dump, table)
from models.baseline.reference import Observation, METHODS, WINDOWS_MS

SPLITS = ROOT / "datasets/splits" / RUN
RESULTS = ROOT / "results/baseline"
CSV = OUT / "measurements_100ms.csv"
PARTS = ("training","validation","test")
DEVELOP = PARTS[:2]
BINS = ("0-5","5-10","10-25","25-50","50-100","100+")
SECOND = 1_000_000_000
GUARD = max(SECOND,max(WINDOWS_MS)*1_000_000)
KEYS = ["recording_run_id","session_id","frame_id","timestamp_ns","track_id"]
ID_FIELDS = KEYS+["history_start_id","yunet_past_id","left_frame_id","right_frame_id","speed_bin"]


@dataclass(slots=True)
class Item:
    sid: str
    fid: int
    ns: int
    track: int | None
    part: str
    excluded: str
    single: bool
    speed: float | None
    has_kf: bool
    left: int | None
    right: int | None
    start: int
    obs: Observation | None
    target: tuple | None
    past: dict = field(default_factory=dict)

    @property
    def key(self):
        return RUN,self.sid,self.fid,self.ns,self.track

    @property
    def bin(self):
        if self.speed is None:
            return "missing"
        return BINS[bisect_right((5,10,25,50,100),self.speed)]

    @property
    def eligible(self):
        return self.left is not None and not self.excluded

    def availability(self,window):
        return (self.single, self.single and self.speed is not None,
                self.single and window in self.past, self.has_kf)

    def common(self,window):
        return self.eligible and all(self.availability(window))


def pair(r,x,y):
    require(bool(r[x])==bool(r[y]),(x,r["frame_id"]))
    if not r[x]:
        return None
    vals = float(r[x]),float(r[y])
    require(all(map(isfinite,vals)),r["frame_id"])
    return vals


def load_split():
    meta=read_json(RAW/"run.json")
    t0=meta["start_ns"]
    length=meta["limit_s"]*SECOND
    cuts=[t0+length*p//100 for p in (70,85)]
    order={s["session_id"]:s["number"] for s in meta["segments"]}
    require(meta["recording_run_id"]==RUN and len(order)==12,"manifest")
    rows={}
    prev=None
    seen=set()
    boundaries=[]
    with CSV.open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            ns,fid=int(r["timestamp_ns"]),int(r["frame_id"])
            sid=r["session_id"]
            tid=int(r["track_id"]) if r["track_id"] else None
            require(r["recording_run_id"]==RUN and sid in order and fid not in rows
                    and t0<=ns<t0+length and int(r["target_time_ns"])==ns+HORIZON
                    and float(r["kf_horizon_ms"])==100,fid)
            part=PARTS[bisect_right(cuts,ns)]
            reason="buffer" if any(c-GUARD<=ns<c+GUARD for c in cuts) else ""
            single=r["detection_status"]=="DETECTED" and r["face_count"]=="1"
            require(single==bool(r["face_x"])==bool(r["face_y"]),fid)
            require(bool(tid)==(r["tracking_state"] in ("DETECTED","FLOW_TRACKED"))
                    and not (tid and r["detection_status"]=="AMBIGUOUS"),fid)
            if prev:
                require(ns>prev.ns and fid==prev.fid+1,fid)
                if prev.sid!=sid:
                    require(order[sid]==order[prev.sid]+1,sid)
                    boundaries.append(dict(before=prev.fid,after=fid,gap_ns=ns-prev.ns,
                                           same_track=bool(tid and tid==prev.track)))
            start=fid
            if tid:
                if prev and tid==prev.track:
                    require(ns-prev.ns<=MAX_STEP and r["tracking_source"]=="OPTICAL_FLOW",fid)
                    start=prev.start
                    # Kayıtlı KF ve LK durumunu başka kümeden veya tampondan devralma.
                    if not reason and (rows[start].part!=part or rows[start].excluded):
                        reason="carried_state"
                else:
                    require(tid not in seen and r["tracking_source"]=="YUNET",fid)
                    seen.add(tid)
            vel=pair(r,"velocity_x","velocity_y")
            speed=hypot(*vel) if vel else None
            kf=r["kf_valid"]=="1" and bool(r["kf_future_x"]) and bool(r["kf_future_y"])
            left=int(r["left_frame_id"]) if r["left_frame_id"] else None
            right=int(r["right_frame_id"]) if r["right_frame_id"] else None
            require(bool(left)==bool(right)==bool(r["target_x"])==bool(r["target_y"]),fid)
            obs=target=None
            if part in DEVELOP and not reason:
                obs=Observation(ns,pair(r,"face_x","face_y"),vel,
                                pair(r,"kf_future_x","kf_future_y") if kf else None)
                target=pair(r,"target_x","target_y")
            prev=Item(sid,fid,ns,tid,part,reason,single,speed,kf,left,right,start,obs,target)
            rows[fid]=prev
    require(len(rows)==meta["frames"]==90000 and len(boundaries)==11,"record count")
    require(sum(bool(r.left) for r in rows.values())==read_json(OUT/"validation.json")["valid"],"labels")
    # Tamponun hemen önündeki hedeflerin sağ dayanağı da güvenli tarafta olmalı.
    for r in rows.values():
        if r.left is None:
            continue
        a,b=rows[r.left],rows[r.right]
        require(r.track and r.start==a.start==b.start and a.single and b.single and
                r.ns<a.ns<=r.ns+HORIZON<=b.ns and b.ns-a.ns<=MAX_SPAN,r.fid)
        if not r.excluded and (r.part!=b.part or b.excluded in ("buffer","carried_state")):
            r.excluded="anchor_guard"
            r.target=None
    make_histories(rows)
    return rows,dict(recording_run_id=RUN,source_sha256=sha256(CSV.read_bytes()).hexdigest(),
                     start_ns=t0,end_ns=t0+length,cuts_ns=cuts,guard_each_side_ns=GUARD,
                     segment_boundaries=boundaries,window_grid_ms=WINDOWS_MS)


def make_histories(rows):
    # Geçmişin kullanılabilirliği, o geçmiş karenin hedefi olup olmadığına bağlı değildir.
    times,ids=[],[]
    prev=None
    for r in rows.values():
        if (not prev or prev.part!=r.part or prev.track!=r.track or not r.track
                or r.excluded in ("buffer","carried_state")):
            times.clear()
            ids.clear()
        if r.single and r.track and r.excluded not in ("buffer","carried_state"):
            if r.eligible:
                for window in WINDOWS_MS:
                    i=bisect_left(times,r.ns-window*1_000_000)
                    if i<len(times):
                        r.past[window]=ids[i]
            times.append(r.ns)
            ids.append(r.fid)
        prev=r


def export_split(rows,manifest,window):
    SPLITS.mkdir(exist_ok=True,parents=True)
    manifest.update(selected_window_ms=window, test_scored=False, counts={})
    table(SPLITS/"assignment.csv",KEYS+["part","exclusion","label_available","safe_label","common","speed_bin"],
          ((*r.key,r.part,r.excluded,int(r.left is not None),int(r.eligible),int(r.common(window)),r.bin)
           for r in rows.values()))
    bin_rows=[]
    common_tracks=[]
    for part in PARTS:
        raw=[r for r in rows.values() if r.part==part]
        safe=[r for r in raw if r.eligible]
        common=[r for r in safe if r.common(window)]
        common_tracks.append({r.track for r in common})
        table(SPLITS/(part+"_common.csv"),ID_FIELDS,
              ((*r.key,r.start,r.past[window],r.left,r.right,r.bin) for r in common))
        counts=dict(raw=len(raw),raw_labels=sum(r.left is not None for r in raw),
                    excluded_frames=dict(Counter(r.excluded for r in raw if r.excluded)),
                    excluded_labels=dict(Counter(r.excluded for r in raw if r.excluded and r.left)),
                    safe_labels=len(safe),common=len(common),common_tracks=len(common_tracks[-1]),
                    available={m:sum(r.availability(window)[i] for r in safe) for i,m in enumerate(METHODS)})
        require(counts["raw_labels"]==len(safe)+sum(counts["excluded_labels"].values()),part)
        manifest["counts"][part]=counts
        for key in (*BINS,"missing"):
            bin_rows.append((part,key,*(sum(r.bin==key for r in group) for group in (raw,safe,common))))
        for r in common:
            a,b,p=rows[r.left],rows[r.right],rows[r.past[window]]
            require(r.start==p.start==a.start==b.start and p.part==r.part==a.part==b.part
                    and p.ns<r.ns<a.ns<=r.ns+HORIZON<=b.ns and not p.excluded
                    and not any(x.excluded in ("buffer","carried_state") for x in (a,b))
                    and r.ns-p.ns<=window*1_000_000,r.fid)
    require(sum(map(len,common_tracks))==len(set.union(*common_tracks)),"shared track")
    table(SPLITS/"speed_counts.csv",["part","speed_px_s","all_frames","safe_labels","common"],bin_rows)
    dump(SPLITS/"manifest.json",manifest)
