"""Aşama 12 şekilleri. Yeniden eğitim gerektirmez."""
import json
import os
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd

from ml_data import RESULT, BASE, FEATURES, BINS, read, check

_cache=tempfile.TemporaryDirectory()
os.environ["MPLCONFIGDIR"]=_cache.name
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

NAVY,SLATE,TEAL,ORANGE,BLUE,PLUM="#162E47","#51697D","#00786B","#BB4C20","#2B63A9","#794C91"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":NAVY,
                     "axes.labelcolor":SLATE,"axes.edgecolor":"#DAE2E9","axes.spines.top":False,
                     "axes.spines.right":False,"xtick.color":SLATE,"ytick.color":SLATE,
                     "axes.axisbelow":True,"grid.color":"#E0E8ED","legend.frameon":False})


def fmt(v,d=2):
    return f"{v:.{d}f}".replace(".",",")


def canvas(i,title,subtitle,n=1):
    f,aa=plt.subplots(1,n,figsize=(11,6.6),squeeze=False)
    f.subplots_adjust(left=.1,right=.965,bottom=.16,top=.764,wspace=.26)
    f.text(.056,.937,f"{i:02d}    /    MAKİNE ÖĞRENMESİ     •     100 ms",weight="bold",color=TEAL,fontsize=10)
    f.text(.056,.871,title,weight="bold",fontsize=18)
    f.text(.056,.819,subtitle,color=SLATE,fontsize=10)
    return f,aa[0]


def finish(f,name,note):
    f.text(.055,.045,note,color=SLATE,fontsize=9)
    f.savefig(RESULT/(name+".png"),dpi=300,facecolor="white")
    plt.close(f)


def draw():
    cfg=json.loads((RESULT/"experiment.json").read_bytes())
    direct,delta=cfg["best_direct"],cfg["best_delta"]
    labels={"position":"Sabit konum","velocity_lk":"Sabit hız · LK","velocity_yunet":"Sabit hız · YuNet",
            "kalman":"Kalman","lr_direct":"LR · doğrudan","lr_delta":"LR · delta",
            direct:"RF · doğrudan",delta:"RF · delta","rf_weighted":"RF · ağırlıklı"}
    colors=dict(zip(labels,[SLATE,BLUE,"#65768E","#777B92",TEAL,TEAL,"#A06038",ORANGE,PLUM]))
    v=read(RESULT/"comparison.csv").set_index("model").loc[list(labels)]
    rows=read(RESULT/"validation_predictions.csv")
    check(len(rows)==3159 and (v.n==3159).all(),"validation size")
    ids=np.arange(len(v))
    f,(ax,)=canvas(1,"Ortak karelerde 100 ms konum hatası",
        "3.159 doğrulama karesi   •   Çubuklar ortalamayı, noktalar P95 değerini gösterir.")
    f.subplots_adjust(left=.215)
    ax.grid(axis="x")
    for i,(m,r) in enumerate(v.iterrows()):
        ax.barh(i,r.mean_px,.52,color=colors[m])
        ax.text(r.mean_px+.1,i,fmt(r.mean_px,3),va="center",size=9)
        ax.scatter(r.p95_px,i,color=colors[m],s=34)
        ax.text(r.p95_px+.15,i,fmt(r.p95_px,3),va="center",size=9)
    ax.set(yticks=ids,yticklabels=list(labels),xlabel="Öklid hatası (px)",xlim=(0,12.15))
    ax.invert_yaxis()
    finish(f,"01_comparison","RF satırları her hedef türünün en iyi ayarını ve tek ağırlıklı varyantı gösterir. Küçük değer daha iyidir.")

    s=read(RESULT/"validation_by_speed.csv").set_index("speed").loc[BINS]
    f,(ax,)=canvas(2,"Hız gruplarına göre ortalama konum hatası",
        "Mevcut LK hızının büyüklüğü (px/s)   •   Alt sınır dahil   •   Hücreler doğrulama ortalaması (px)")
    f.subplots_adjust(left=.215,bottom=.19,right=.925)
    z=s[list(labels)].to_numpy().T
    pic=ax.imshow(z,cmap="YlGnBu",aspect="auto",vmin=0)
    ax.set(yticks=ids,yticklabels=list(labels),xticks=np.arange(6),
           xticklabels=[f"{b}\nn = {n}" for b,n in zip(BINS,s.n)])
    for (i,j),val in np.ndenumerate(z):
        ax.text(j,i,fmt(val),va="center",ha="center",color="white" if val>z.max()*.54 else NAVY)
    f.colorbar(pic,ax=ax,pad=.025,fraction=.04,label="Piksel")
    finish(f,"02_speed","En hızlı grupta yalnızca 58 kare var. Ardışık kareler aynı hareketin parçaları olabilir.")

    f,(ax,)=canvas(3,"Eğitim ve doğrulama hataları arasındaki fark",
        "36.052 eğitim karesi ve 3.159 doğrulama karesi   •   Öklid hatasının ortalaması")
    f.subplots_adjust(left=.215)
    ax.grid(axis="x")
    ax.hlines(ids,v.train_mean_px,v.mean_px,color="#BACBD4",lw=2)
    ax.scatter(v.train_mean_px,ids,color=BLUE,label="Eğitim",s=52)
    ax.scatter(v.mean_px,ids,color=ORANGE,label="Doğrulama",s=52)
    ax.set(yticks=ids,yticklabels=list(labels),xlabel="Hata (px)",xlim=(0,4.1))
    for i,gap in enumerate(v.gap_px):
        ax.text(4.06,i,"+"+fmt(gap),ha="right",va="center",color=SLATE)
    ax.invert_yaxis()
    ax.legend(loc="upper right",bbox_to_anchor=(.88,1.09),ncol=2,fontsize=9)
    finish(f,"03_train_validation","Sağdaki sayılar doğrulama eksi eğitim hatasıdır (px). Kümelerin hareket dağılımları da farklıdır.")

    line_models=["velocity_lk","lr_direct",delta,"rf_weighted"]
    f,axes=canvas(4,"Hareket sırasında hedef ve tahmin koordinatları",
        "Aşama 11’de seçilen yüksek hızlı doğrulama dizisi   •   YuNet tabanlı hedefler   •   İz 500",2)
    seq=read(BASE/"sequences.csv").set_index("example").loc["B"]
    ex=rows[rows.frame_id.between(seq["first"],seq["last"])]
    check(len(ex)==20 and ex.track_id.nunique()==1,"sequence")
    f.subplots_adjust(top=.698,bottom=.18)
    t=(ex.timestamp_ns-ex.timestamp_ns.iloc[0])/1e6
    for ax,key in zip(axes,"xy"):
        ax.grid()
        for m,pattern in zip(line_models,["--","-","-.",":"]):
            ax.plot(t,ex[m+"_"+key],pattern,lw=1.9,color=colors[m],label=labels[m])
        ax.plot(t,ex["target_"+key],"o-",color=NAVY,lw=1,ms=3.5,label="YuNet hedefi")
        ax.set(xlabel="İlk hedef anından süre (ms)",ylabel=key.upper()+" (px)")
        if key=="y":
            ax.invert_yaxis()
    f.legend(*axes[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.52,.782),ncol=5,fontsize=9)
    finish(f,"04_coordinates","Kareler 76.268–76.287. Görüntüde Y aşağı artar. LR’nin iki hedef biçimi aynı koordinatları üretir.")

    f,(ax,)=canvas(5,"Konum hatalarının birikimli dağılımı",
        "Her eğri, belirtilen hata sınırını aşmayan doğrulama karelerinin yüzdesini gösterir.")
    ax.grid()
    for m,style in zip([*line_models,direct,"kalman"],["--","-","-.",":","--",":"]):
        x=np.sort(rows[m+"_error"])
        ax.step(x,np.arange(1,len(x)+1)*100/len(x),where="post",color=colors[m],ls=style,lw=1.9,label=labels[m])
    ax.set(xscale="log",xlabel="Hata sınırı (px, logaritmik ölçek)",ylabel="Birikimli oran (%)",ylim=(0,102))
    ax.set_xticks([.05,.1,.2,.5,1,2,5,10,20,50],["0,05","0,1","0,2","0,5","1","2","5","10","20","50"])
    ax.legend(loc="lower right",fontsize=9)
    finish(f,"05_distribution","Aynı karede birden fazla yöntemin hatası benzer olduğunda eğriler üst üste gelebilir.")

    im=read(RESULT/"importances.csv").set_index("model")
    f,(ax,)=canvas(6,"Random Forest hangi girdilerle dallandı?",
        "Eğitimde safsızlık azalmasına dayalı göreli önem   •   Her modelin toplamı %100")
    f.subplots_adjust(left=.205,right=.94,top=.7)
    idx=np.arange(len(FEATURES))
    for k,m in enumerate([direct,delta,"rf_weighted"]):
        ax.barh(idx+(k-1)*.25,im.loc[m,FEATURES].astype(float)*100,.23,color=colors[m],label=labels[m])
    ax.grid(axis="x")
    ax.set(yticks=idx,yticklabels=FEATURES,xlabel="Önem (%)")
    ax.invert_yaxis()
    ax.legend(loc="lower center",bbox_to_anchor=(.49,1.008),ncol=3,fontsize=9)
    finish(f,"06_importance","Önemler nedensellik göstermez. İlişkili girdiler arasında katkı paylaşılabilir.")

    f,(ax,)=canvas(7,"Yüksek hatalar ve hareket hızı",
        "Her doğrulama karesi için mevcut LK hızı ile 100 ms tahmin hatası arasındaki ilişki")
    ax.grid()
    for m in ["velocity_lk","lr_direct"]:
        ax.scatter(rows.speed_px_s,rows[m+"_error"],s=10,color=colors[m],alpha=.27,label=labels[m],edgecolors="none")
    worst=rows.nlargest(5,"lr_direct_error")
    ax.scatter(worst.speed_px_s,worst.lr_direct_error,s=68,facecolors="none",edgecolors=ORANGE,label="En yüksek 5 LR hatası")
    ax.set(xlabel="Hız (px/s)",ylabel="Öklid hatası (px)")
    ax.legend(loc="upper left",fontsize=9)
    finish(f,"07_high_errors","Noktalar yalnızca doğrulama kümesini kapsar. Yüksek hız tek başına hata nedenini açıklamaz.")

    # Doğrudan ormanın en büyük hatasının bulunduğu iz. Model seçimi için kullanılmaz.
    worst_id=rows.loc[rows[direct+"_error"].idxmax(),"track_id"]
    trace=rows[rows.track_id==worst_id]
    training=read(BASE/"training_predictions.csv",usecols=["method","target_x"])
    upper=training.loc[training.method=="position","target_x"].max()
    f,(ax,)=canvas(8,"Doğrudan ormanın en büyük hatasının görüldüğü iz",
        f"İz {worst_id}   •   X koordinatı   •   Kesikli çizgi eğitim hedeflerinin en büyük X değerini gösterir.")
    t=(trace.timestamp_ns-trace.timestamp_ns.iloc[0])/1e9
    ax.grid()
    ax.axhline(upper,color=SLATE,ls="--",lw=1.5,label="Eğitim üst sınırı")
    for col,label,color in [("target_x","YuNet hedefi",NAVY),(direct+"_x",labels[direct],colors[direct]),
                            (delta+"_x",labels[delta],TEAL)]:
        ax.scatter(t,trace[col],s=14,label=label,color=color)
    ax.set(xlabel="İlk ortak örnekten geçen süre (s)",ylabel="Yatay konum (px)")
    ax.legend(loc="best",fontsize=9)
    finish(f,"08_range","Yalnızca ortak doğrulama kareleri gösterilir. Noktalar arasındaki zaman boşlukları doldurulmadı.")


if __name__=="__main__":
    draw()
