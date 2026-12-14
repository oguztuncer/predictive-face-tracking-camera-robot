"""Küçük denetim. Model eğitmez, yalnızca eğitim ve doğrulama satırlarını kullanır."""
import json
import numpy as np
from PIL import Image

from lstm_data import (Sequences,RESULT,MODELS,LENGTHS,SIZES,FEATURES,read,check,
                       MAX_STEP_NS,digest,write_json)
from models.deep_learning.network import restore,predict


def main():
    data=Sequences()
    info=json.loads((RESULT/"selection.json").read_bytes())
    check(not info["test_scored"] and info["split_hashes"]==data.hashes,"split")
    for part in SIZES:
        for w in LENGTHS:
            seq=data.indices(part,w)
            check((np.diff(data.fid[seq],axis=1)==1).all(),"skipped frame")
            gaps=np.diff(data.ns[seq],axis=1)
            check(((gaps>0)&(gaps<=MAX_STEP_NS)).all(),"dt")
            check((data.track[seq]==data.track[seq[:,0:1]]).all() and data.good[seq].all(),"track")
            check(np.isfinite(data.x[seq]).all(),"missing input")
            check(np.array_equal(data.fid[seq[:,-1]],data.keys[part].frame_id[data.masks[part][w]]),"identity")
            check((data.ns[seq]<=data.ns[seq[:,-1:]]).all(),"future input")
    config=read(RESULT/"candidates.csv")
    check(3<=len(config)<=4 and config.common_n.nunique()==1,"window comparison")
    check(config.iloc[config.common_mean_px.argmin()]["name"]==info["selected"],"selection")
    for row in config.itertuples(index=False):
        net,cfg=restore(MODELS,row.name)
        check(cfg["inputs"]==FEATURES and cfg["state_sha256"]==digest(MODELS/(row.name+".pt")),"model")
        w=cfg["window"]
        source=data.x[np.unique(data.indices("training",w))]
        np.testing.assert_allclose(source.mean(axis=0),cfg["mean"],atol=1e-9)
        np.testing.assert_allclose(source.std(axis=0),cfg["scale"],atol=1e-9)
        h=read(RESULT/(row.name+"_history.csv"))
        check(len(h)<=40 and h.validation_mean_px.argmin()+1==cfg["best_epoch"],"early stopping")
        x,dy=data.arrays("validation",w,True)
        err=np.linalg.norm(predict(net,cfg,x)-(x[:,-1,1:3]+dy),axis=1)
        check(abs(err.mean()-row.common_mean_px)<1e-4,row.name)
    tab=read(RESULT/"comparison.csv")
    for cohort,g in tab.groupby("cohort"):
        pred=read(RESULT/(cohort+"_predictions.csv"))
        check(pred.frame_id.is_unique and len(pred)==len(data.indices("validation",info["window"],cohort=="common")),"IDs")
        for name,block in g.groupby("model"):
            bins=block[~block.speed.isin(["all","ge50"])]
            errors=pred[name+"_error"].to_numpy()
            check(bins.n.sum()==len(pred) and np.isfinite(errors).all(),"speed coverage")
            np.testing.assert_allclose(np.average(bins.mean_px,weights=bins.n),errors.mean(),atol=1e-8)
    images=sorted(RESULT.glob("*.png"))
    check(len(images)>=7,"plots")
    for p in images:
        with Image.open(p) as im:
            check(im.width>=2400 and im.info["dpi"][0]>=299,p)
            im.verify()
    result=dict(test_scored=False,checkpoints=len(config),plots=len(images),checks="passed")
    write_json(RESULT/"checks.json",result)
    print(result)


if __name__=="__main__":
    main()
