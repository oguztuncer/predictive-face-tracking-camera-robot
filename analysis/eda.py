"""Windows'ta çalıştırma: python -B analysis/eda.py"""
import csv
import math
from bisect import bisect_right
from collections import Counter, namedtuple
from itertools import groupby
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocessing.targets import (COLUMNS, EXTRA, OUT, RUN, ROOT, EDA, FEATURES, convert,
                                   read_json, table, dump, require, connected)
from dictionary import dictionary

Record = namedtuple("Record", COLUMNS + EXTRA)
TIME_KEYS = ["yunet_inference_ms","tracking_ms","kalman_ms","queue_wait_ms","processing_ms","recording_ms"]


def records(info):
    with (OUT/"measurements_100ms.csv").open(encoding="utf-8-sig",newline="") as f:
        data = csv.reader(f)
        require(next(data)==COLUMNS+EXTRA,"schema")
        prev = None
        for line in data:
            raw = [convert(k,v) for k,v in zip(COLUMNS,line)]
            extra = [fn(v) if v else None for fn,v in zip(
                (str,float,int,float,float,str,int,int,float,float),line[len(COLUMNS):])]
            r = Record(*raw,*extra)
            require(r.recording_run_id==RUN and r.target_time_ns==r.timestamp_ns+100_000_000,r.frame_id)
            require((r.target_x is None)==(r.target_y is None)==(r.left_frame_id is None),r.frame_id)
            if prev:
                require(prev.timestamp_ns<r.timestamp_ns and r.frame_id==prev.frame_id+1,r.frame_id)
            prev = r
            yield r


def stats(values):
    x = sorted(v for v in values if v is not None)
    if not x:
        return {"n":0}
    n = len(x)
    avg = math.fsum(x)/n
    def q(p):
        return x[math.ceil(p*n)-1]
    return dict(n=n, mean=avg, std=math.sqrt(math.fsum((v-avg)**2 for v in x)/n),
                min=x[0],p05=q(.05),p25=q(.25),median=(x[(n-1)//2]+x[n//2])/2,
                p75=q(.75),p95=q(.95),max=x[-1])


def speed(r):
    return math.hypot(r.velocity_x,r.velocity_y) if r.velocity_x is not None else None


def speed_bins(rows):
    # 10 px/s, sabit hızda 100 ms içinde yalnızca 1 px değişime karşılık gelir.
    edges=[5,10,25,50,100]
    counts=[0]*7
    for r in rows:
        v = speed(r)
        counts[6 if v is None else bisect_right(edges,v)] += 1
    return dict(zip(["[0,5)","[5,10)","[10,25)","[25,50)","[50,100)","[100,inf)","missing"],counts))


def motion_reference(complete):
    ref = {}
    ref["displacement_lt_1px"] = sum(math.hypot(r.target_x-r.face_x,r.target_y-r.face_y)<1 for r in complete)
    ref["displacement_lt_2px"] = sum(math.hypot(r.target_x-r.face_x,r.target_y-r.face_y)<2 for r in complete)
    ref["tracks"] = len({r.track_id for r in complete})
    return ref


def tracks_and_losses(rows):
    tracks, losses = [], []
    for tid,g in groupby(rows,lambda r:r.track_id):
        if tid is None:
            continue
        group = list(g)
        a,b = group[0],group[-1]
        require(all(connected(x,y) for x,y in zip(group,group[1:])),tid)
        tracks.append((tid,a.frame_id,b.frame_id,len(group),(b.timestamp_ns-a.timestamp_ns)/1e9,
                       sum(r.face_count==1 for r in group),sum(r.target_x is not None for r in group)))
    require(len(tracks)==len({t[0] for t in tracks}),"track reuse")
    for flag,g in groupby(rows, lambda r:r.detection_status=="NO_FACE"):
        if flag:
            group=list(g)
            a,b=group[0],group[-1]
            losses.append((a.frame_id,b.frame_id,len(group),(b.timestamp_ns-a.timestamp_ns)/1e9))
    table(EDA/"tracks.csv",["track_id","first","last","frames","span_s","single","targets"],tracks)
    table(EDA/"no_face.csv",["first","last","frames","span_s"],losses)
    return tracks,losses


def drift(rows):
    # YuNet ile aynı anda ölçülen LK konumu. Yeniden başlatılan karelerin sıfır farkı hariç.
    diffs = []
    start = {}
    for r in rows:
        if r.track_id is None:
            continue
        age = (r.timestamp_ns-start.setdefault(r.track_id,r.timestamp_ns))/1e9
        if r.tracking_source=="OPTICAL_FLOW" and r.face_count==1:
            dx,dy = r.track_x-r.face_x,r.track_y-r.face_y
            diffs.append((r.track_id,age,dx,dy,math.hypot(dx,dy)))
    by_age = []
    for lo,hi in [(0,1),(1,5),(5,15),(15,30),(30,math.inf)]:
        subset = [v for v in diffs if lo<=v[1]<hi]
        d = stats(v[4] for v in subset)
        by_age.append((lo,hi,len({v[0] for v in subset}),len(subset),d.get("mean"),d.get("median"),d.get("p95")))
    table(EDA/"drift_by_age.csv",["from_s","until_s","tracks","n","mean_px","median_px","p95_px"],by_age)
    pairs=[]
    for tid,g in groupby(diffs,lambda v:v[0]):
        group=list(g)
        early=[x[4] for x in group if x[1]<1]
        late=[x[4] for x in group if 5<=x[1]<6]
        if early and late:
            pairs.append((tid,sum(early)/len(early),sum(late)/len(late)))
    table(EDA/"drift_pairs.csv",["track_id","first_second_px","sixth_second_px"],pairs)
    out = {"distance":stats(v[4] for v in diffs),"age":by_age,
           "paired_change":stats(b-a for _,a,b in pairs),"paired_increase":sum(b>a for _,a,b in pairs)}
    # JSON'da sonsuz üst sınır boş bırakılır.
    out["age"]=[(lo,hi if math.isfinite(hi) else None,*s) for lo,hi,*s in by_age]
    for idx,k in [(2,"x"),(3,"y")]:
        v = [d[idx] for d in diffs]
        out[k] = dict(bias=sum(v)/len(v),mae=sum(map(abs,v))/len(v),
                      rmse=math.sqrt(sum(x*x for x in v)/len(v)))
    return out


def main():
    info = read_json(OUT/"validation.json")
    rows = list(records(info))
    require(len(rows)==info["rows"] and Counter(r.target_status for r in rows)==info["statuses"],"coverage")
    dictionary(info,rows)
    tracks,losses = tracks_and_losses(rows)
    labels = [r for r in rows if r.target_x is not None]
    single = [r for r in labels if r.face_count==1]
    complete = [r for r in labels if all(getattr(r,k) is not None for k in FEATURES)]
    require(len(labels)==info["valid"],"targets")
    # Sadece beyaz listedeki mevcut/geçmiş girdiler. Sıra anahtarı ayrı dosyada.
    table(OUT/"X_complete.csv",FEATURES,([getattr(r,k) for k in FEATURES] for r in complete))
    table(OUT/"y_complete.csv",["target_x","target_y"],((r.target_x,r.target_y) for r in complete))
    table(OUT/"keys_complete.csv",["recording_run_id","session_id","frame_id","timestamp_ns","track_id"],
          ((RUN,r.session_id,r.frame_id,r.timestamp_ns,r.track_id) for r in complete))
    counts = {k:len(v) for k,v in [("labels",labels),("single",single),("complete",complete)]}
    groups = dict(all=rows,labels=labels,complete=complete)
    metrics = {k:stats(getattr(r,k) for r in rows) for k in
               ["run_dt_ms","face_x","face_y","bbox_w","bbox_h","yunet_confidence","velocity_x",
                "velocity_y","flow_points","bracket_ms",*TIME_KEYS]}
    metrics["tracks_s"]=stats(t[4] for t in tracks)
    metrics["track_length"]=stats(t[3] for t in tracks)
    metrics["loss_frames"]=stats(t[2] for t in losses)
    metrics["loss_span_s"]=stats(t[3] for t in losses)
    for k,v in groups.items():
        metrics["speed_"+k]=stats(speed(r) for r in v)
    metrics["target_displacement_px"]=stats(math.hypot(r.target_x-r.face_x,r.target_y-r.face_y) for r in single)
    summary = dict(recording_run_id=RUN, n=len(rows), candidates=counts, stats=metrics,
                   speed_bins={k:speed_bins(v) for k,v in groups.items()}, drift=drift(rows),
                   motion_reference=motion_reference(complete),
                   detection=Counter(r.detection_status for r in rows),
                   tracking=Counter(r.tracking_state for r in rows), longest_losses=sorted(losses,key=lambda x:-x[2])[:10],
                   target_reasons=info["statuses"], targets_over_boundary=info["crossing"])
    dump(EDA/"summary.json",summary)
    table(EDA/"descriptive.csv",["field",*metrics["face_x"].keys()],([k,*v.values()] for k,v in metrics.items()))
    parts=[]
    for i,(sid,g) in enumerate(groupby(rows,lambda r:r.session_id),1):
        group = list(g)
        parts.append([i,sid,len(group),sum(r.face_count==1 for r in group),
                      sum(r.face_count==0 for r in group),sum(r.tracking_state=="LOST" for r in group),
                      sum(r.target_x is not None for r in group)])
    table(EDA/"segments.csv",["number","session_id","n","single","no_face","lost","targets"],parts)
    print(counts,summary["speed_bins"],summary["drift"])
    if "--tables-only" not in sys.argv:
        from figures import render
        render(rows,info,tracks,summary)


if __name__=="__main__":
    main()
