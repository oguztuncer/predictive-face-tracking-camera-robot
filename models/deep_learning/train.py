"""python -B models/deep_learning/train.py   (Windows proje sanal ortamı)"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
from importlib.metadata import version
from pathlib import Path
import platform
import random
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from evaluation.lstm_data import (Sequences,MODELS,RESULT,LENGTHS,FEATURES,ML,KEY,RUN,
                                  read,write_json,check,digest)
from models.deep_learning.network import DeltaLSTM,restore,predict

SEED=42
MAX_EPOCHS=40
BATCH=128
PATIENCE=5
RATE=.001


def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True


def tensor(data,device):
    return torch.as_tensor(data,dtype=torch.float32,device=device)


@torch.inference_mode()
def errors(model,x,y):
    model.eval()
    diff=torch.cat([model(t) for t in x.split(1024)])-y
    return float(diff.square().mean()),float(diff.norm(dim=1).mean())


def train_one(data,window,hidden,environment):
    seed_all()
    device=environment["device"]
    name=f"lstm_w{window}_h{hidden}"
    x,y=data.arrays("training",window)
    vx,vy=data.arrays("validation",window,common=True)
    # Fit her benzersiz eğitim karesine bir kez. Hedefler piksel cinsinde kalır.
    unique=np.unique(data.indices("training",window))
    scaler=StandardScaler().fit(data.x[unique])
    tx,ty=tensor((x-scaler.mean_)/scaler.scale_,device),tensor(y,device)
    valid=tensor((vx-scaler.mean_)/scaler.scale_,device)
    truth=tensor(vy,device)
    model=DeltaLSTM(hidden).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=RATE)
    loss_fn=nn.MSELoss()
    history=[]
    best=float("inf")
    best_epoch=0
    path=MODELS/(name+".pt")
    started=perf_counter()
    for epoch in range(1,MAX_EPOCHS+1):
        model.train()
        order=torch.randperm(len(tx),device=device)
        for idx in order.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss=loss_fn(model(tx[idx]),ty[idx])
            loss.backward()
            optimizer.step()
        train_loss,train_err=errors(model,tx,ty)
        valid_loss,valid_err=errors(model,valid,truth)
        check(np.isfinite([train_loss,train_err,valid_loss,valid_err]).all(),name)
        history.append(dict(model=name,epoch=epoch,train_mse=train_loss,validation_mse=valid_loss,
                            train_mean_px=train_err,validation_mean_px=valid_err))
        if valid_err<best:
            best=valid_err
            best_epoch=epoch
            torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},path)
        if epoch==1 or epoch%5==0:
            print(name,epoch,"train_mse",round(train_loss,5),"val_px",round(valid_err,6),flush=True)
        if epoch-best_epoch>=PATIENCE:
            break
    elapsed=perf_counter()-started
    pd.DataFrame(history).to_csv(RESULT/(name+"_history.csv"),index=False)
    cfg=dict(name=name,window=window,hidden=hidden,layers=1,dense=16,activation="ReLU",
             input_size=9,output_size=2,output_activation="linear",inputs=FEATURES,run=RUN,
             targets=["delta_x","delta_y"],target_scaled=False,horizon_ms=100,
             parameters=sum(p.numel() for p in model.parameters()),optimizer="Adam",
             loss="MSELoss",learning_rate=RATE,batch_size=BATCH,max_epochs=MAX_EPOCHS,
             patience=PATIENCE,seed=SEED,mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),
             scaler_unique_training_rows=len(unique),train_n=len(x),selection_n=len(vx),
             best_epoch=best_epoch,epochs=len(history),training_s=elapsed,selection_mean_px=best,
             state_sha256=digest(path),bytes=path.stat().st_size,environment=environment)
    write_json(MODELS/(name+".json"),cfg)
    model,cfg=restore(MODELS,name,device)
    # Diskteki en iyi ağırlıklarla, koordinatlara dönüştürerek yeniden ölç.
    stats={}
    for cohort,shared in (("common",True),("available",False)):
        X,Y=data.arrays("validation",window,shared)
        xy=predict(model,cfg,X)
        e=np.linalg.norm(xy-(X[:,-1,1:3]+Y),axis=1)
        stats[cohort+"_n"]=len(e)
        stats[cohort+"_mean_px"]=float(e.mean())
        stats[cohort+"_p95_px"]=float(np.quantile(e,.95,method="inverted_cdf"))
    check(abs(best-stats["common_mean_px"])<1e-5,name+" checkpoint")
    print("BEST",name,best_epoch,len(history),stats,flush=True)
    keys=["name","window","hidden","parameters","train_n","best_epoch","epochs","bytes","training_s"]
    return {**{k:cfg[k] for k in keys},**stats}


def main():
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    device="cuda" if torch.cuda.is_available() else "cpu"
    environment=dict(device=device,python=platform.python_version(),platform=platform.platform(),
        cpu=platform.processor(),gpu=torch.cuda.get_device_name(0) if device=="cuda" else None,
        torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
        packages={k:version(k) for k in ("numpy","pandas","scikit-learn","matplotlib","joblib","scipy")})
    print(environment,flush=True)
    data=Sequences()
    data.export()
    MODELS.mkdir(exist_ok=True,parents=True)
    entries=[train_one(data,w,32,environment) for w in LENGTHS]
    best32=min(entries,key=lambda r:r["common_mean_px"])
    # Kapasite kontrolü yalnızca ilk mimari aynı karelerde LR'yi geçemediyse.
    prior=read(ML/"validation_predictions.csv")
    check(prior[KEY].equals(data.keys["validation"][KEY]),"ML IDs")
    lr=float(prior.loc[data.masks["validation"]["common"],"lr_delta_error"].mean())
    if best32["common_mean_px"]>=lr:
        entries.append(train_one(data,best32["window"],64,environment))
    winner=min(entries,key=lambda r:r["common_mean_px"])
    pd.DataFrame(entries).to_csv(RESULT/"candidates.csv",index=False)
    write_json(RESULT/"selection.json",dict(selected=winner["name"],window=winner["window"],
        policy="min common validation mean Euclidean pixel error",lr_on_common_px=lr,
        hidden64_rule="only if best h32 >= LR on common validation",split_hashes=data.hashes,
        source_sha256=data.manifest["source_sha256"],environment=environment,test_scored=False))
    print("SELECTED",winner,"LR common",lr,flush=True)


if __name__=="__main__":
    main()
