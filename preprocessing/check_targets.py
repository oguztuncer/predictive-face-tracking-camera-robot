"""Kritik eşikler, sızıntı ve diske yazılan dosyaların birebir hizası."""
import csv
from contextlib import ExitStack
from itertools import chain
from targets import (COLUMNS, FEATURES, RAW, RUN, OUT, Row, read_json, label,
                     require, HORIZON, MAX_SPAN)


def cases():
    ns = 2**54+1
    base = Row(*([None]*len(COLUMNS)))._replace(session_id="a",face_x=1.,face_y=10.,
        frame_id=1,timestamp_ns=ns,track_id=1,tracking_state="DETECTED",face_count=1)
    a = base._replace(frame_id=2,timestamp_ns=ns+60_000_000)
    b = a._replace(frame_id=3,timestamp_ns=a.timestamp_ns+MAX_SPAN,face_x=5.,face_y=12.,session_id="b")
    require(label([base,a,b],0)[1][:2]==(3.,11.),"80 ms")
    require(label([base,a,b._replace(timestamp_ns=b.timestamp_ns+1)],0)[0]=="span_gt_80ms","80 ms + 1 ns")
    require(label([base,a,b._replace(timestamp_ns=ns+HORIZON)],0)[0]=="exact","exact")
    require(not label([base,a],0)[1],"extrapolation")
    require(not label([base,a._replace(face_count=0),b],0)[1],"future left")
    for changed in (a._replace(track_id=2),a._replace(tracking_state="LOST"),
                    a._replace(tracking_state="AMBIGUOUS"),a._replace(frame_id=4)):
        require(not label([base,changed,b],0)[1],"continuity")
    require(label([base,a,b],0)==label([base,a,b._replace(kf_future_x=10000)],0),"Kalman leakage")


def check_files():
    with ExitStack() as stack:
        def reader(path):
            return csv.DictReader(stack.enter_context(path.open(encoding="utf-8-sig",newline="")))
        raw=chain.from_iterable(reader(RAW/s["session_id"]/"measurements.csv")
                                for s in read_json(RAW/"run.json")["segments"])
        x,y,keys,excluded=[reader(OUT/f) for f in
                          ("X_complete.csv","y_complete.csv","keys_complete.csv","rejected.csv")]
        require(x.fieldnames==FEATURES and y.fieldnames==["target_x","target_y"],"fields")
        total=reject=complete=0
        for r,source in zip(reader(OUT/"measurements_100ms.csv"),raw,strict=True):
            total+=1
            require(r["recording_run_id"]==RUN and all(r[k]==source[k] for k in COLUMNS),total)
            require(int(r["target_time_ns"])-int(source["timestamp_ns"])==HORIZON,total)
            if not r["target_x"]:
                entry=next(excluded)
                require(entry["reason"]==r["target_status"] and entry["frame_id"]==r["frame_id"],total)
                reject+=1
            elif all(r[k] for k in FEATURES):
                for f in (x,y,keys):
                    require(next(f)=={k:r[k] for k in f.fieldnames},total)
                complete+=1
        require(all(next(f,None) is None for f in (x,y,keys,excluded)),"extra rows")
        print("PASS raw, ns, rejection, X/y/keys",total,reject,complete)


if __name__=="__main__":
    cases()
    check_files()
