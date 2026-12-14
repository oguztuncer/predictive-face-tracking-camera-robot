"""Aşama 12. Çift çıktılı modelleri sadece Aşama 11 eğitim kimliklerinde eğit."""
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter, perf_counter_ns

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from evaluation.ml_data import (FEATURES, TARGET, RESULT, WEIGHTS, SIZES, SOURCE, RUN,
                                check, load, digest, SPLITS)

SEED = 42
JOBS = min(5,max(1,(os.cpu_count() or 2)-1))
# Ortadaki ayara göre her seferinde bir etkeni değiştir.
GRID = [(100,16,5),(100,8,5),(100,None,5),(100,16,2),(100,16,10),(200,16,5)]
CENTER = [FEATURES.index("face_x"),FEATURES.index("face_y")]


def predict(bundle, x):
    """Girdi [n,9]. Delta modelinde çıktıyı mutlak piksel koordinatına çevir."""
    y = bundle["estimator"].predict(x)
    if bundle["approach"]=="delta":
        y = y+x[:,CENTER]
    return y


def benchmark(bundle,x):
    for row in x[:10]:
        predict(bundle,row[None,:])
    elapsed=[]
    for i in np.linspace(0,len(x)-1,128,dtype=int):
        one=x[i:i+1]
        t=perf_counter_ns()
        predict(bundle,one)
        elapsed.append((perf_counter_ns()-t)/1e6)
    return dict(single_mean_ms=float(np.mean(elapsed)),single_median_ms=float(np.median(elapsed)),
                single_p95_ms=float(np.quantile(elapsed,.95,method="inverted_cdf")))


def main():
    frames,_,hashes=load()
    RESULT.mkdir(parents=True,exist_ok=True)
    WEIGHTS.mkdir(parents=True,exist_ok=True)
    x={k:np.ascontiguousarray(df[FEATURES].to_numpy(dtype=np.float64)) for k,df in frames.items()}
    y={k:df[TARGET].to_numpy(dtype=np.float64) for k,df in frames.items()}
    training=x["training"]
    speed=frames["training"].speed_px_s.to_numpy()
    # Önceden belirlenmiş, üst sınırı 3 olan eğitim ağırlıkları.
    weights=np.select([speed>=50,speed>=25,speed>=10],[3.,2.,1.5],default=1.)
    packages={k:version(k) for k in ("numpy","pandas","scikit-learn","matplotlib","joblib","scipy")}
    config=dict(run=RUN,python=platform.python_version(),platform=platform.platform(),cpu=platform.processor(),
                packages=packages,inputs=FEATURES,targets=TARGET,random_state=SEED,train_jobs=JOBS,
                training_ids=hashes["training"],validation_ids=hashes["validation"],counts=SIZES,
                source_sha256=digest(SOURCE),split_sha256=digest(SPLITS/"manifest.json"),
                grid=GRID,weight_rules={"0-10":1,"10-25":1.5,"25-50":2,"50+":3},
                single_timing="Windows predict + coordinate conversion, 1 worker, warmup 10, n=128",
                test_scored=False)
    results=[]
    predictions={part:{} for part in SIZES}
    importance=[]

    def fit(name,approach,params=None,weighted=False):
        is_rf=params is not None
        if is_rf:
            trees,depth,leaf=params
            model=RandomForestRegressor(n_estimators=trees,max_depth=depth,min_samples_leaf=leaf,
                                        n_jobs=JOBS,random_state=SEED)
        else:
            model=make_pipeline(StandardScaler(),LinearRegression())
        target=y["training"]
        if approach=="delta":
            target=target-training[:,CENTER]
        t=perf_counter()
        model.fit(training,target,**({"sample_weight":weights} if weighted else {}))
        seconds=perf_counter()-t
        if is_rf:
            # Tek kare gecikmesi ölçülürken iş parçacığı kurma maliyetinden kaçın.
            model.set_params(n_jobs=1)
            importance.append(dict(model=name,**dict(zip(FEATURES,model.feature_importances_))))
            settings=model.get_params()
        else:
            np.testing.assert_allclose(model[0].mean_,training.mean(axis=0),atol=1e-10)
            settings=dict(scaler=model[0].get_params(),linear=model[1].get_params())
        record=dict(model=name,family="RF" if is_rf else "LR",approach=approach,
                    grid_entry=params,weighted=weighted,fit_s=seconds,settings=settings)
        bundle=dict(estimator=model,**record,**config)
        for part in SIZES:
            pred=predict(bundle,x[part])
            check(pred.shape==(SIZES[part],2) and np.isfinite(pred).all(),name)
            predictions[part][name]=pred
            errors=np.linalg.norm(pred-y[part],axis=1)
            record[part+"_mean_px"]=float(errors.mean())
            record[part+"_p95_px"]=float(np.quantile(errors,.95,method="inverted_cdf"))
        path=WEIGHTS/(name+".joblib")
        joblib.dump(bundle,path,compress=1)
        restored=joblib.load(path)
        np.testing.assert_allclose(predict(restored,x["validation"][:8]),
                                   predictions["validation"][name][:8],atol=1e-9,rtol=1e-10)
        record.update(benchmark(restored,x["validation"]),bytes=path.stat().st_size,sha256=digest(path))
        results.append(record)
        print(name,params,"fit_s",round(seconds,3),"train",round(record["training_mean_px"],6),
              "val",round(record["validation_mean_px"],6),"p95",round(record["validation_p95_px"],6),
              flush=True)

    for approach in ("direct","delta"):
        fit("lr_"+approach,approach)
    for pred in predictions.values():
        # Konum da doğrusal girdiler arasındadır. İki OLS formu sayısal olarak eşdeğerdir.
        np.testing.assert_allclose(pred["lr_direct"],pred["lr_delta"],atol=1e-7,rtol=0)
    for i,params in enumerate(GRID,1):
        for approach in ("direct","delta"):
            fit(f"rf_{approach}_{i}",approach,params)
    best={}
    for approach in ("direct","delta"):
        pool=[r for r in results if r["family"]=="RF" and r["approach"]==approach]
        best[approach]=min(pool,key=lambda r:r["validation_mean_px"])
    chosen=min(best.values(),key=lambda r:r["validation_mean_px"])
    fit("rf_weighted",chosen["approach"],chosen["grid_entry"],True)
    config.update(best_direct=best["direct"]["model"],best_delta=best["delta"]["model"],
                  weighted_parent=chosen["model"],models=results,
                  selected=min(results,key=lambda r:r["validation_mean_px"])["model"])
    (RESULT/"experiment.json").write_text(json.dumps(config,indent=2,allow_nan=False),encoding="utf-8")
    pd.DataFrame(importance).to_csv(RESULT/"importances.csv",index=False)
    pd.DataFrame(results).drop(columns=["settings"]).to_csv(RESULT/"models.csv",index=False)
    for part,values in predictions.items():
        np.savez_compressed(RESULT/(part+"_ml.npz"),frame_id=frames[part].frame_id.to_numpy(),**values)
    print("Selection",config["selected"],"weighted parent",chosen["model"])


if __name__=="__main__":
    main()
