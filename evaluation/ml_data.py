"""Aşama 11 kimliklerini salt okunur kullan. Test satırlarını model akışına alma."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = "run_example"
SOURCE = ROOT / "datasets/processed" / RUN / "measurements_100ms.csv"
SPLITS = ROOT / "datasets/splits" / RUN
BASE = ROOT / "results/baseline"
RESULT = ROOT / "results/machine_learning"
WEIGHTS = ROOT / "models/machine_learning/artifacts"
KEY = ["recording_run_id","session_id","frame_id","timestamp_ns","track_id"]
FEATURES = ["run_dt_ms","face_x","face_y","bbox_w","bbox_h","yunet_confidence",
            "velocity_x","velocity_y","flow_points"]
TARGET = ["target_x","target_y"]
SIZES = {"training":36052,"validation":3159}
BINS = ["0-5","5-10","10-25","25-50","50-100","100+"]
BASELINES = ["position","velocity_lk","velocity_yunet","kalman"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path, **kwargs):
    return pd.read_csv(path,encoding="utf-8-sig",**kwargs)


def load():
    manifest = json.loads((SPLITS/"manifest.json").read_bytes())
    check(manifest["recording_run_id"]==RUN and manifest["counts"]["test"]["common"]==6514,"manifest")
    check(digest(SOURCE)==manifest["source_sha256"],"Aşama 11 kaynak özeti değişti")
    # Sadece kayıt başlangıcından ikinci kesime kadar olan satırlar.
    n = sum(manifest["counts"][part]["raw"] for part in SIZES)
    df = read(SOURCE,nrows=n,usecols=KEY+FEATURES+TARGET+["left_frame_id","right_frame_id"],
              dtype={"track_id":"Int64","timestamp_ns":"int64"})
    cut1,cut2 = manifest["cuts_ns"]
    guard = manifest["guard_each_side_ns"]
    check(df.timestamp_ns.is_monotonic_increasing and df.timestamp_ns.max()<cut2 and
          df.frame_id.is_unique and len(df)==n,"sıra")
    frames = df.set_index("frame_id")
    data,refs,hashes = {},{},{}
    for part,size in SIZES.items():
        path = SPLITS / f"{part}_common.csv"
        hashes[part] = digest(path)
        keys = read(path)
        check(len(keys)==size and keys.frame_id.is_unique and keys.frame_id.is_monotonic_increasing,
              part+" örnek sayısı")
        rows = keys.merge(df,on=KEY+["left_frame_id","right_frame_id"],how="left",
                          validate="one_to_one",sort=False)
        check(np.isfinite(rows[FEATURES+TARGET].to_numpy(dtype=float)).all(),part+" eksik veri")
        check(rows.frame_id.equals(keys.frame_id) and (rows.recording_run_id==RUN).all(),part)
        start = manifest["start_ns"] if part=="training" else cut1+guard
        end = cut1-guard if part=="training" else cut2-guard
        for name in ["history_start_id","yunet_past_id","left_frame_id","right_frame_id"]:
            anchor = frames.loc[keys[name]]
            t = anchor.timestamp_ns.to_numpy()
            check(((start<=t)&(t<end)).all() and np.array_equal(anchor.track_id,keys.track_id),name)
        check(rows.timestamp_ns.between(start,end,inclusive="left").all(),part+" tampon")
        speed = np.hypot(rows.velocity_x,rows.velocity_y)
        group = np.array(BINS)[np.searchsorted([5,10,25,50,100],speed,side="right")]
        check(np.array_equal(group,rows.speed_bin),"hız grupları")
        rows["speed_px_s"] = speed
        data[part] = rows
        ref = read(BASE / f"{part}_predictions.csv")
        check(len(ref)==4*size,"referans boyutu")
        refs[part] = {}
        for name in BASELINES:
            block = ref[ref.method==name].reset_index(drop=True)
            check(block[KEY].equals(keys[KEY]),part+" referans anahtarları "+name)
            np.testing.assert_allclose(block[TARGET],rows[TARGET],rtol=0,atol=1e-9)
            refs[part][name] = block[["pred_x","pred_y"]].to_numpy()
        xy = rows[["face_x","face_y"]].to_numpy()
        flow = rows[["velocity_x","velocity_y"]].to_numpy()
        np.testing.assert_allclose(refs[part]["velocity_lk"],xy+0.1*flow,rtol=0,atol=1e-9)
    check(set(data["training"].track_id).isdisjoint(data["validation"].track_id),"ortak iz")
    return data,refs,hashes


if __name__=="__main__":
    data,refs,hashes=load()
    for part,r in data.items():
        errors=np.linalg.norm(refs[part]["velocity_lk"]-r[TARGET].to_numpy(),axis=1)
        print(part,len(r),float(errors.mean()),np.quantile(errors,.95,method="inverted_cdf"))
