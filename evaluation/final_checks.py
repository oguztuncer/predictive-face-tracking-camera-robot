"""Yalnızca kaydedilmiş sonuçları, kimlikleri ve protokolü denetler."""
import json
from datetime import datetime
import numpy as np
import pandas as pd
from PIL import Image
from final_data import OUT, LOCK, SPLITS, SOURCE, KEY, METHODS, digest, obj, verify_lock


def verify():
    protocol = verify_lock()
    receipt = obj(OUT/"test_opened.json")
    assert receipt["frozen_sha256"] == digest(LOCK)
    assert datetime.fromisoformat(protocol["frozen_at_utc"]) < datetime.fromisoformat(receipt["opened_at_utc"])
    assert receipt["ids_sha256"] == digest(SPLITS/"test_common.csv")
    assert receipt["assignment_sha256"] == digest(SPLITS/"assignment.csv")
    assert protocol["source_sha256"] == digest(SOURCE)
    limit = protocol["models"]["hybrid"]["threshold_px_s"]
    thresholds = pd.read_csv(OUT/"thresholds.csv")
    assert limit == thresholds.sort_values(["mean_px","threshold"]).threshold.iloc[0]
    checks = dict(protocol_sha256=digest(LOCK), locked_files=len(protocol["sha256"]), threshold=limit,
                  frozen_before_test=True, source_and_split_verified=True)
    for part, total in [("validation",3159), ("test",6514)]:
        d = pd.read_csv(OUT/f"{part}_predictions.csv")
        original = pd.read_csv(SPLITS/f"{part}_common.csv")
        assert len(d)==total and d[KEY].equals(original[KEY]) and not d[KEY].duplicated().any()
        assert np.all(np.diff(d.timestamp_ns)>0)
        use = d.window_ok & d.speed_px_s.lt(limit)
        assert np.array_equal(d.route, np.where(~d.window_ok,"lr_no_window",np.where(use,"lstm","lr_speed")))
        assert np.array_equal(d.selected_model, np.where(use,"lstm","lr_delta"))
        for axis in ("x","y"):
            assert d["lstm_"+axis].notna().equals(d.window_ok)
            np.testing.assert_array_equal(d["hybrid_"+axis], np.where(use,d["lstm_"+axis],d["lr_delta_"+axis]))
        for m in METHODS:
            error = np.hypot(d[m+"_x"]-d.target_x, d[m+"_y"]-d.target_y)
            np.testing.assert_allclose(error, d[m+"_error"], atol=1e-9, rtol=0, equal_nan=True)
        metrics = pd.read_csv(OUT/f"{part}_metrics.csv")
        for r in metrics.itertuples():
            s = d.loc[d.window_ok] if r.cohort=="A" else d
            if r.speed!="all":
                s=s.loc[s.speed_px_s.ge(50) if r.speed=="ge50" else s.speed_bin.eq(r.speed)]
            assert len(s)==r.n==r.available and s.track_id.nunique()==r.tracks
            e = s[r.model+"_error"]
            np.testing.assert_allclose([e.mean(),e.median(),np.quantile(e,.95,method="inverted_cdf"),e.max()],
                                       [r.mean_px,r.median_px,r.p95_px,r.max_px],atol=1e-9,rtol=0)
        checks[part] = dict(ids=len(d), window=int(d.window_ok.sum()), routes=d.route.value_counts().to_dict(),
                            metrics_checked=len(metrics))
    ci = pd.read_csv(OUT/"test_bootstrap.csv")
    scores = metrics.set_index(["cohort","speed","model"]).mean_px
    assert len(ci)==(28+21)*8 and (ci.reps==1000).all()
    for r in ci.itertuples():
        delta = scores[r.cohort,r.speed,r.first]-scores[r.cohort,r.speed,r.second]
        assert abs(r.difference_px-delta)<1e-9
    equal = ci[(ci.speed=="ge50") & (ci["first"]=="hybrid") & (ci.second=="lr_delta")]
    assert len(equal)==2 and (equal[["low95","high95"]]==0).all().all()
    checks["paired_comparisons"]=len(ci)
    images = sorted(OUT.glob("*.png"))
    assert len(images)>=11
    for file in images:
        with Image.open(file) as im:
            assert im.width >= 3000 and im.info["dpi"][0] > 299
            im.verify()
    checks["png"]=len(images)
    checks["status"]="passed"
    (OUT/"checks.json").write_text(json.dumps(checks,indent=2),encoding="utf-8")
    print(checks)


if __name__ == "__main__":
    verify()
