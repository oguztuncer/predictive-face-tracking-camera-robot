"""Kesintisiz, t karesiyle biten pencereler. Geçmiş satırlarda hedef aranmaz."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation.ml_data import (SPLITS,SOURCE,RESULT as ML,FEATURES,KEY,TARGET,RUN,SIZES,
                                check,digest,read,BINS)

RESULT=ROOT/"results/deep_learning"
MODELS=ROOT/"models/deep_learning/artifacts"
LENGTHS=(5,10,15)
MAX_STEP_NS=150_000_000
HORIZON_NS=100_000_000


def write_json(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")


class Sequences:
    def __init__(self):
        self.manifest=json.loads((SPLITS/"manifest.json").read_bytes())
        prev=json.loads((ML/"experiment.json").read_bytes())
        check(prev["source_sha256"]==self.manifest["source_sha256"]==digest(SOURCE),"source")
        check(prev["split_sha256"]==digest(SPLITS/"manifest.json"),"split")
        check(prev["inputs"]==FEATURES and prev["counts"]==SIZES,"schema")
        n=sum(self.manifest["counts"][p]["raw"] for p in SIZES)
        extra=["tracking_state","detection_status","face_count","image_width","image_height",
               "target_time_ns","left_frame_id","right_frame_id","alpha","kf_future_x","kf_future_y"]
        # Okuma test kesiminden önce biter. Tam tablo sırası tüm ara kareleri korur.
        d=read(SOURCE,nrows=n,usecols=KEY+FEATURES+TARGET+extra,
               dtype={"timestamp_ns":"int64","track_id":"Int64","target_time_ns":"int64"})
        a=read(SPLITS/"assignment.csv",nrows=n,dtype={"track_id":"Int64","timestamp_ns":"int64"})
        check(a[KEY].equals(d[KEY]) and a.part.isin(SIZES).all() and len(d)==n,"assignment")
        self.df=d
        self.x=d[FEATURES].to_numpy(dtype=np.float64)
        self.ns=d.timestamp_ns.to_numpy()
        self.fid=d.frame_id.to_numpy()
        self.guard=self.manifest["guard_each_side_ns"]
        c1,c2=self.manifest["cuts_ns"]
        check(self.ns[-1]<c2 and (d.recording_run_id==RUN).all(),"run")
        dt=np.diff(self.ns)
        check((dt>0).all() and (np.diff(self.fid)==1).all(),"frame order")
        np.testing.assert_allclose(dt/1e6,d.run_dt_ms.iloc[1:],atol=1e-6,rtol=0)
        self.track=d.track_id.to_numpy(dtype=np.int64,na_value=-1)
        active=(self.track>0)&d.tracking_state.isin(["FLOW_TRACKED","DETECTED"]).to_numpy()
        active &= (d.face_count<=1).to_numpy() & (d.detection_status!="AMBIGUOUS").to_numpy()
        active &= ~a.exclusion.isin(["buffer","carried_state"]).to_numpy()
        # Bir bölüm geçişinde aynı iz ve gerçek zaman sürekliliği varsa geçmiş devam eder.
        cont=(active[1:] & active[:-1] & (np.diff(self.track)==0) & (dt<=MAX_STEP_NS)
              & (np.diff(d.image_width)==0) & (np.diff(d.image_height)==0)
              & (a.part.to_numpy()[1:]==a.part.to_numpy()[:-1]))
        self.block=np.cumsum(np.r_[True,~cont])
        self.good=active & (d.face_count==1).to_numpy() & (d.detection_status=="DETECTED").to_numpy()
        self.good &= np.isfinite(self.x).all(axis=1)
        self.keys={}
        self.ends={}
        self.masks={}
        self.reasons={}
        self.hashes={}
        for part,count in SIZES.items():
            path=SPLITS/(part+"_common.csv")
            self.hashes[part]=digest(path)
            check(self.hashes[part]==prev[part+"_ids"],part)
            keys=read(path)
            ind=np.flatnonzero(((a.part==part)&(a.common==1)).to_numpy())
            check(len(ind)==count and (a.safe_label.iloc[ind]==1).all(),part+" size")
            for k in KEY+["left_frame_id","right_frame_id"]:
                check(np.array_equal(d[k].to_numpy()[ind],keys[k].to_numpy()),part+" "+k)
            lo,hi=((self.manifest["start_ns"],c1-self.guard) if part=="training" else
                   (c1+self.guard,c2-self.guard))
            left=keys.left_frame_id.to_numpy(dtype=np.int64)-self.fid[0]
            right=keys.right_frame_id.to_numpy(dtype=np.int64)-self.fid[0]
            check(((ind<left)&(left<=right)&(right<n)).all(),part+" anchors")
            t=self.ns[ind]+HORIZON_NS
            check(np.array_equal(t,d.target_time_ns.to_numpy()[ind]),"target time")
            check(((lo<=self.ns[ind])&(self.ns[left]<=t)&(t<=self.ns[right])&
                   (self.ns[right]<hi)&(self.ns[right]-self.ns[left]<=80_000_000)&
                   (self.block[ind]==self.block[right])).all(),part+" target continuity")
            check((d.face_count.to_numpy()[np.r_[left,right]]==1).all(),part+" anchor detection")
            xy=d[["face_x","face_y"]].to_numpy()
            w=(t-self.ns[left])/np.maximum(1,self.ns[right]-self.ns[left])
            np.testing.assert_allclose(xy[left]+w[:,None]*(xy[right]-xy[left]),
                                       d[TARGET].to_numpy()[ind],atol=1e-8,rtol=0)
            self.keys[part]=keys
            self.ends[part]=ind
            self.masks[part]={}
            self.reasons[part]={}
            for length in LENGTHS:
                start=ind-length+1
                safe=np.maximum(0,start)
                same=((start>=0)&(self.ns[safe]>=lo)&(self.block[safe]==self.block[ind])&
                      (self.ns[ind]-self.ns[safe]<=self.guard))
                # Geçersiz satırı atlayıp iki yanını birleştirme.
                complete=np.logical_and.reduce([self.good[np.maximum(0,ind-j)] for j in range(length)])
                self.masks[part][length]=same & complete
                self.reasons[part][length]=(int((~same).sum()),int((same & ~complete).sum()))
            self.masks[part]["common"]=np.logical_and.reduce(list(self.masks[part].values()))
            check(self.masks[part]["common"].any(),part+" empty")
        check(set(self.keys["training"].track_id).isdisjoint(self.keys["validation"].track_id),"track leak")

    def indices(self,part,length,common=False):
        end=self.ends[part][self.masks[part]["common" if common else length]]
        return end[:,None]+np.arange(1-length,1)

    def arrays(self,part,length,common=False):
        ids=self.indices(part,length,common)
        x=self.x[ids]
        y=self.df[TARGET].to_numpy()[ids[:,-1]]
        return x,y-x[:,-1,1:3]

    def export(self):
        RESULT.mkdir(parents=True,exist_ok=True)
        coverage=[]
        for part,count in SIZES.items():
            ids=self.keys[part][KEY+["left_frame_id","right_frame_id","speed_bin"]].copy()
            for size in LENGTHS:
                mask=self.masks[part][size]
                ids[f"w{size}"]=mask
                idx=self.indices(part,size)
                span=(self.ns[idx[:,-1]]-self.ns[idx[:,0]])/1e6
                broken,missing=self.reasons[part][size]
                coverage.append(dict(part=part,window=size,n=len(idx),denominator=count,coverage=len(idx)/count,
                                     discontinuous=broken,incomplete=missing,span_median_ms=np.median(span),
                                     span_max_ms=span.max(),cross_section=int(np.sum(
                                     self.df.session_id.to_numpy()[idx[:,0]]!=self.df.session_id.to_numpy()[idx[:,-1]]))))
            ids["all_windows"]=self.masks[part]["common"]
            ids.to_csv(RESULT/(part+"_windows.csv"),index=False)
        tab=pd.DataFrame(coverage)
        tab.to_csv(RESULT/"coverage.csv",index=False)
        print(tab.to_string(index=False),flush=True)


if __name__=="__main__":
    Sequences().export()
