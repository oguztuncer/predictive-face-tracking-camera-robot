"""Kısa kayıt ve metrik doğrulaması. Test dosyası kullanılmaz."""
import json
import sys
import joblib
import numpy as np
from PIL import Image
from ml_data import ROOT,WEIGHTS,RESULT,SIZES,FEATURES,TARGET,read,digest,load,check

sys.path.insert(0,str(ROOT))
from models.machine_learning.train import predict,GRID


def main():
    cfg=json.loads((RESULT/"experiment.json").read_bytes())
    frames,_,_=load()
    metrics=read(RESULT/"metrics_all.csv")
    check(set(metrics.part)==set(SIZES) and not cfg["test_scored"],"Küme")
    check(len(cfg["models"])==2*len(GRID)+3 and len(GRID)<=8,"Adaylar")
    valid=frames["validation"]
    x=valid[FEATURES].to_numpy(dtype=float)
    y=valid[TARGET].to_numpy(dtype=float)
    with np.load(RESULT/"validation_ml.npz",allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["frame_id"],valid.frame_id)
        for r in cfg["models"]:
            name=r["model"]
            path=WEIGHTS/(name+".joblib")
            check(digest(path)==r["sha256"] and path.stat().st_size==r["bytes"],name)
            model=joblib.load(path)
            check(model["inputs"]==FEATURES and model["approach"]==r["approach"],name)
            idx=np.arange(0,len(x),200)
            np.testing.assert_allclose(predict(model,x[idx]),archive[name][idx],atol=1e-8,rtol=0)
            errors=np.hypot(*(archive[name]-y).T)
            np.testing.assert_allclose(errors.mean(),r["validation_mean_px"],atol=1e-9,rtol=0)
            if r["family"]=="LR":
                np.testing.assert_allclose(model["estimator"][0].mean_,
                    frames["training"][FEATURES].mean().to_numpy(),atol=1e-9)
            else:
                check(model["estimator"].random_state==42,name)
    for part,n in SIZES.items():
        split=metrics[metrics.part==part]
        for m,g in split.groupby("model"):
            bins=g[~g.speed.isin(["all","ge50"])]
            check(bins.n.sum()==n and (g.available==g.n).all(),m)
            np.testing.assert_allclose(np.average(bins.mean_px,weights=bins.n),
                                       g.loc[g.speed=="all","mean_px"].item(),rtol=0,atol=1e-8)
    files=sorted(RESULT.glob("*.png"))
    check(len(files)==8,"Grafik sayısı")
    for path in files:
        with Image.open(path) as im:
            check(im.size==(3300,1980) and abs(im.info["dpi"][0]-300)<.1,path)
            im.verify()
    result=dict(checked_models=len(cfg["models"]),sizes=SIZES,plots=len(files),
                test_scored=False,checks="passed")
    (RESULT/"checks.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(result)


if __name__=="__main__":
    main()
