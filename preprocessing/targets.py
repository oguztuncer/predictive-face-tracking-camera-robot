"""Doğal hareket kaydının tamsayı zamanlı, tek yönlü veri hazırlığı."""
import csv
import hashlib
import json
import math
from bisect import bisect_left
from collections import Counter, namedtuple
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from collector.data_recorder import COLUMNS

RUN = "run_example"
RAW = ROOT / "datasets/natural" / RUN
OUT = ROOT / "datasets/processed" / RUN
EDA = ROOT / "results/eda"
HORIZON = 100_000_000
MAX_SPAN = 80_000_000
MAX_STEP = 150_000_000   # Mevcut takipçi için metadata ile doğrulanır.
Row = namedtuple("Row", COLUMNS)
TEXT = set("session_id image_path detection_status tracking_state tracking_source".split())
FLAGS = set("image_saved face_detected kf_updated kf_valid".split())
INT = set("frame_id timestamp_ns rtp_timestamp track_id image_width image_height face_count flow_points".split())
REQUIRED = TEXT | FLAGS | (INT - {"track_id"}) | set(
    "elapsed_ms yunet_inference_ms tracking_ms kf_horizon_ms kalman_ms queue_wait_ms processing_ms recording_ms".split())
FEATURES = "run_dt_ms face_x face_y bbox_w bbox_h yunet_confidence velocity_x velocity_y flow_points".split()
EXTRA = ("recording_run_id run_dt_ms target_time_ns target_x target_y target_status "
         "left_frame_id right_frame_id bracket_ms alpha").split()


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def read_json(path):
    return json.loads(path.read_bytes())


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def table(path, header, records):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(records)


def dtype(key):
    if key in TEXT:
        return "string"
    if key in FLAGS:
        return "bool (0/1)"
    return "int64" if key in INT else "float64"


def convert(k, v):
    if v == "":
        require(k not in REQUIRED, f"Eksik alan {k}")
        return None
    if k in TEXT:
        return v
    if k in INT or k in FLAGS:
        n = int(v)
        require(0 <= n < 2**63 and (k not in FLAGS or n in (0, 1)), k)
        return n
    x = float(v)
    require(math.isfinite(x), k)
    return x


def check_row(r):
    fid = r.frame_id
    require(r.image_saved and r.image_path == f"frames/frame_{fid:08d}.jpg", fid)
    require(r.face_detected == (r.face_count > 0) and r.detection_status ==
            ("NO_FACE" if not r.face_count else "DETECTED" if r.face_count == 1 else "AMBIGUOUS"), fid)
    single = r.face_count == 1
    tracked = r.tracking_state in ("DETECTED", "FLOW_TRACKED")
    require(r.tracking_state in ("DETECTED", "FLOW_TRACKED", "LOST", "AMBIGUOUS"), fid)
    require((r.tracking_state == "AMBIGUOUS") == (r.face_count > 1), fid)
    require(r.tracking_source == {"DETECTED":"YUNET", "FLOW_TRACKED":"OPTICAL_FLOW"}.get(
        r.tracking_state, "NONE"), fid)
    for present, vals in (
        (single, (r.face_x,r.face_y,r.bbox_x,r.bbox_y,r.bbox_w,r.bbox_h,r.yunet_confidence)),
        (tracked, (r.track_id, r.track_x, r.track_y)),
        (r.tracking_source == "OPTICAL_FLOW", (r.displacement_x,r.displacement_y,r.velocity_x,r.velocity_y)),
        (r.kf_valid, (r.kf_x,r.kf_y,r.kf_vx,r.kf_vy,r.kf_future_x,r.kf_future_y))):
        require(all((v is not None) == present for v in vals), ("null",fid))
    require((r.kf_pred_x is None) == (r.kf_pred_y is None) and r.kf_horizon_ms == 100, fid)
    require(not r.kf_updated or (single and tracked and r.kf_valid), fid)
    if single:
        require(0.65 <= r.yunet_confidence <= 1 and r.bbox_w > 0 and r.bbox_h > 0
                and 0 <= r.bbox_x < r.bbox_x+r.bbox_w <= r.image_width+1e-6
                and 0 <= r.bbox_y < r.bbox_y+r.bbox_h <= r.image_height+1e-6, fid)
        require(abs(r.face_x-r.bbox_x-r.bbox_w/2)<1e-5 and abs(r.face_y-r.bbox_y-r.bbox_h/2)<1e-5, fid)


def load():
    run = read_json(RAW/"run.json")
    require(run["recording_run_id"] == RUN and len(run["segments"]) == 12, RUN)
    rows, hashes, order = [], {}, {}
    for part in run["segments"]:
        sid = part["session_id"]
        folder = RAW / sid
        meta, summary = [read_json(folder / name) for name in ("metadata.json","summary.json")]
        require(meta["session_id"] == sid == summary["session_id"] and RUN in meta["notes"]
                and meta["algorithms"]["tracker"]["max_gap_ms"] == MAX_STEP/1e6
                and summary["status"] == "normal" and sid not in order, sid)
        order[sid] = part["number"]
        src = folder / "measurements.csv"
        digest = hashlib.sha256(src.read_bytes()).hexdigest()
        manifest = (RAW/(sid+".sha256")).read_text(encoding="ascii").splitlines()
        require(digest+"  measurements.csv" in manifest, sid+" SHA256")
        hashes[sid] = digest
        prev, count = None, 0
        with src.open(encoding="utf-8-sig", newline="") as f:
            data = csv.reader(f)
            require(next(data) == COLUMNS and len(COLUMNS)==47, sid+" schema")
            for line in data:
                require(len(line)==47, (sid,count))
                r = Row(*(convert(k,v) for k,v in zip(COLUMNS,line)))
                require(r.session_id == sid, sid)
                check_row(r)
                if prev is None:
                    start = r.timestamp_ns
                    require(r.dt_ms is None, sid)
                else:
                    require(r.timestamp_ns > prev and r.dt_ms is not None and
                            abs(r.dt_ms-(r.timestamp_ns-prev)/1e6)<1e-6,r.frame_id)
                require(abs(r.elapsed_ms-(r.timestamp_ns-start)/1e6)<1e-6,r.frame_id)
                rows.append(r)
                prev = r.timestamp_ns
                count += 1
        require(count == part["frames"] == summary["frames_recorded"],sid)
    rows.sort(key=lambda r:r.timestamp_ns)
    require(len(rows)==run["frames"]==90000 and len({r.frame_id for r in rows})==len(rows), "count")
    require(rows[0].timestamp_ns == run["first_frame_ns"] and
            rows[-1].timestamp_ns == run["last_frame_ns"],"time limits")
    for a,b in zip(rows,rows[1:]):
        require(b.timestamp_ns>a.timestamp_ns and b.frame_id>a.frame_id,"sequence")
        require(a.session_id==b.session_id or order[b.session_id]==order[a.session_id]+1,"order")
    return rows, hashes


def active(r):
    return r.track_id is not None and r.tracking_state in ("DETECTED","FLOW_TRACKED") and r.face_count <= 1


def connected(a,b):
    return (active(a) and active(b) and a.track_id==b.track_id and b.frame_id==a.frame_id+1
            and 0 < b.timestamp_ns-a.timestamp_ns <= MAX_STEP
            and (a.image_width,a.image_height)==(b.image_width,b.image_height))


def label(rows,i):
    """İki dayanak da t'den sonra olmalı. Tam eşleşmede tek ölçüm yeterli."""
    current = rows[i]
    t = current.timestamp_ns + HORIZON
    if not active(current):
        return "current_"+current.tracking_state, ()
    if t > rows[-1].timestamp_ns:
        return "run_end", ()
    left = None
    for j in range(i+1,len(rows)):
        b = rows[j]
        if not active(b):
            return "future_"+b.tracking_state, ()
        if b.track_id != current.track_id:
            return "track_change", ()
        if not connected(rows[j-1],b):
            return "discontinuity", ()
        if b.timestamp_ns < t:
            if b.face_count==1:
                left = b
            continue
        if b.timestamp_ns == t and b.face_count==1:
            return "exact", (b.face_x,b.face_y,b.frame_id,b.frame_id,0.,0.)
        if left is None:
            return "no_future_left", ()
        gap = b.timestamp_ns-left.timestamp_ns
        if gap > MAX_SPAN:
            return "span_gt_80ms", ()
        if b.face_count==1:
            w = (t-left.timestamp_ns)/gap
            x = left.face_x+w*(b.face_x-left.face_x)
            y = left.face_y+w*(b.face_y-left.face_y)
            return "interpolated",(x,y,left.frame_id,b.frame_id,gap/1e6,w)
    return "no_right", ()


def verify(rows, labels):
    """Bağımsız denetim. Kesintisiz izlerde ikili arama ile iki komşuyu bul."""
    start = 0
    while start<len(rows):
        end = start+1
        while end<len(rows) and connected(rows[end-1],rows[end]):
            end += 1
        valid = [r for r in rows[start:end] if active(r) and r.detection_status=="DETECTED"]
        times = [r.timestamp_ns for r in valid]
        for i in range(start,end):
            t = rows[i].timestamp_ns+HORIZON
            pos = bisect_left(times,t)
            match = None
            if pos<len(times):
                if times[pos]==t:
                    match = valid[pos], valid[pos]
                elif pos and times[pos-1]>rows[i].timestamp_ns and times[pos]-times[pos-1]<=MAX_SPAN:
                    match = valid[pos-1],valid[pos]
            result = labels[i][1]
            require(bool(result)==bool(match), ("coverage",rows[i].frame_id))
            if match:
                a,b = match
                require(result[2:4]==(a.frame_id,b.frame_id),i)
                for axis,k in enumerate(("face_x","face_y")):
                    value = getattr(a,k) if a==b else (
                        getattr(a,k)*(b.timestamp_ns-t)+getattr(b,k)*(t-a.timestamp_ns)
                    )/(b.timestamp_ns-a.timestamp_ns)
                    require(abs(result[axis]-value)<1e-9, ("value",i))
        start = end


def main():
    rows, hashes = load()
    labels = [label(rows,i) for i in range(len(rows))]
    verify(rows,labels)
    OUT.mkdir(parents=True,exist_ok=True)
    EDA.mkdir(parents=True,exist_ok=True)
    counts = Counter(k for k,_ in labels)
    by_id = {r.frame_id:r for r in rows}
    crossing = sum(bool(v) and by_id[v[3]].session_id!=r.session_id for r,(_,v) in zip(rows,labels))
    def records():
        for i,(r,(status,v)) in enumerate(zip(rows,labels)):
            dt = (r.timestamp_ns-rows[i-1].timestamp_ns)/1e6 if i else None
            x,y,l,h,gap,w = v or (None,)*6
            yield (*r,RUN,dt,r.timestamp_ns+HORIZON,x,y,status,l,h,gap,w)
    table(OUT/"measurements_100ms.csv", COLUMNS+EXTRA, records())
    table(OUT/"rejected.csv",["recording_run_id","session_id","frame_id","timestamp_ns","reason"],
          ((RUN,r.session_id,r.frame_id,r.timestamp_ns,k) for r,(k,v) in zip(rows,labels) if not v))
    table(EDA/"boundaries.csv",["last","next","dt_ms","track_before","track_after","continuous","targets"],
          ((a.frame_id,b.frame_id,(b.timestamp_ns-a.timestamp_ns)/1e6,a.track_id,b.track_id,
            int(connected(a,b)),sum(bool(v) and r.session_id==a.session_id and v[3]>=b.frame_id
                                   for r,(_,v) in zip(rows,labels)))
           for a,b in zip(rows,rows[1:]) if a.session_id!=b.session_id))
    info = dict(recording_run_id=RUN, csv_sha256=hashes, rows=len(rows), unique_ids=len(by_id),
                missing={k:sum(v is None for v in col) for k,col in zip(COLUMNS,zip(*rows))},
                types={k:dtype(k) for k in COLUMNS}, horizon_ns=HORIZON, max_span_ns=MAX_SPAN,
                valid=sum(bool(v) for _,v in labels), statuses=counts, crossing=crossing,
                recommended_inputs=FEATURES, labels=["target_x","target_y"],
                audit_only=[k for k in EXTRA if k not in FEATURES+["target_x","target_y"]])
    dump(OUT/"validation.json",info)
    print(len(rows), "verified", info["valid"], counts, "crossing", crossing)


if __name__=="__main__":
    main()
