"""Doğrulama grafikleri. Yalnızca eşlenmiş örneklerin sonuçlarını kullanır."""
import os
import tempfile
import json
import numpy as np

from lstm_data import RESULT,read,BINS,check

cache=tempfile.TemporaryDirectory()
os.environ["MPLCONFIGDIR"]=cache.name
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

INK,GRAY,TEAL,RED,BLUE,VIOLET="#142F48","#51697E","#00776D","#B44420","#3260AB","#724895"
PALETTE=[BLUE,TEAL,RED,VIOLET]
NAMES={"position":"Sabit konum","velocity_lk":"Sabit hız · LK","velocity_yunet":"Sabit hız · YuNet",
       "kalman":"Kalman","lr_delta":"Doğrusal regresyon","rf_delta_5":"RF · delta","lstm":"LSTM"}
COLORS=dict(zip(NAMES,["#889BA8",BLUE,"#596F88","#947480",TEAL,VIOLET,RED]))
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":INK,
    "axes.labelcolor":GRAY,"axes.edgecolor":"#D6E0E8","axes.spines.top":False,
    "axes.spines.right":False,"xtick.color":GRAY,"ytick.color":GRAY,
    "axes.axisbelow":True,"grid.color":"#E0E8ED","legend.frameon":False})


def fmt(v,n=2):
    return f"{v:.{n}f}".replace(".",",")


def page(no,title,sub,n=1):
    f,axes=plt.subplots(1,n,figsize=(11,6.6),squeeze=False)
    f.subplots_adjust(left=.1,right=.96,bottom=.17,top=.75,wspace=.26)
    f.text(.055,.935,f"{no}    /    DERİN ÖĞRENME     •     100 ms",color=TEAL,weight="bold",fontsize=10)
    f.text(.055,.866,title,fontsize=18,weight="bold")
    f.text(.055,.814,sub,color=GRAY,fontsize=10)
    return f,axes[0]


def finish(f,file,foot):
    f.text(.055,.046,foot,color=GRAY,fontsize=9)
    f.savefig(RESULT/(file+".png"),dpi=300,facecolor="white")
    plt.close(f)


def histories(c):
    n=c.common_n.iloc[0]
    f,axes=page("01","Eğitim ve doğrulama kaybı",
        f"MSE (px²)   •   Eğitimde pencereye özgü örnekler, doğrulamada aynı {n} kare kullanıldı.",2)
    g,(ax,)=page("02","Epoch boyunca doğrulama konum hatası",
        f"Ortak {n} örnek   •   Noktalar kaydedilen en iyi ağırlıkların epoch değerini gösterir.")
    for i,r in enumerate(c.itertuples(index=False)):
        h=read(RESULT/(r.name+"_history.csv"))
        label=f"{r.window} kare · {r.hidden} birim"
        for panel,key in zip(axes,["train_mse","validation_mse"]):
            panel.plot(h.epoch,h[key],color=PALETTE[i],lw=2,label=label)
        ax.plot(h.epoch,h.validation_mean_px,color=PALETTE[i],lw=2,label=label)
        ax.scatter(r.best_epoch,r.common_mean_px,s=50,color=PALETTE[i],edgecolors="white",zorder=3)
    for panel,label in zip(axes,["Eğitim","Doğrulama"]):
        panel.set(xlabel="Epoch",ylabel=label+" MSE (px²)")
        panel.grid()
        panel.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set(xlabel="Epoch",ylabel="Ortalama Öklid hatası (px)")
    ax.grid()
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for fig,a in [(f,axes[0]),(g,ax)]:
        fig.subplots_adjust(top=.69)
        fig.legend(*a.get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.52,.785),ncol=4,fontsize=9)
    finish(f,"01_loss","Her epoch sonunda model değerlendirme modunda ölçüldü. Düşük değer daha küçük hata anlamına gelir.")
    finish(g,"02_epochs","En iyi ortalama konum hatası beş epoch boyunca iyileşmediğinde eğitim durur. Üst sınır 40 epoch.")


def windows(c):
    base=c[c.hidden==32].sort_values("window")
    cov=read(RESULT/"coverage.csv")
    f,(ax,bx)=page("03","Geçmiş uzadıkça kapsama ve hata",
        "32 gizli birimli LSTM   •   Sol panelde tüm pencereler için aynı doğrulama karelerinin hatası kullanıldı.",2)
    x=np.arange(3)
    ax.bar(x,base.common_mean_px,color=PALETTE[:3],width=.56)
    for j,v in enumerate(base.common_mean_px):
        ax.text(j,v,fmt(v,3),ha="center",va="bottom")
    ax.set(ylabel="Ortalama hata (px)",ylim=(0,1.18*base.common_mean_px.max()))
    for offset,part,label,color in [(-.18,"training","Eğitim",BLUE),(.18,"validation","Doğrulama",TEAL)]:
        z=cov[cov.part==part].sort_values("window")
        bx.bar(x+offset,100*z.coverage,.34,label=label,color=color)
        for i,v in enumerate(z.coverage):
            bx.text(i+offset,100*v,fmt(100*v,1),ha="center",va="bottom",fontsize=9)
    bx.set(ylabel="Kapsama (%)",ylim=(0,110))
    bx.legend(loc="upper center",ncol=2)
    for a in (ax,bx):
        a.set(xticks=x,xticklabels=["5 kare","10 kare","15 kare"])
        a.grid(axis="y")
    finish(f,"03_windows","Kapsama paydaları eğitimde 36.052 ve doğrulamada 3.159 sabit tahmin anıdır. Eksik girdiler doldurulmadı.")


def compare(df,no,key,sub):
    m=df[df.speed=="all"].set_index("model").loc[list(NAMES)]
    f,(ax,)=page(no,"Aynı karelerde 100 ms tahmin hataları",sub)
    f.subplots_adjust(left=.245)
    ax.grid(axis="x")
    for i,(name,r) in enumerate(m.iterrows()):
        ax.barh(i,r.mean_px,color=COLORS[name],height=.5)
        ax.text(r.mean_px+.08,i,fmt(r.mean_px,3),va="center",fontsize=9)
        ax.scatter(r.p95_px,i,color=COLORS[name],s=44)
        ax.text(r.p95_px+.16,i,fmt(r.p95_px,3),va="center",fontsize=9)
    ax.set(yticks=np.arange(len(m)),yticklabels=list(NAMES.values()),xlabel="Öklid hatası (px)",
           xlim=(0,m.p95_px.max()*1.16))
    ax.invert_yaxis()
    finish(f,key,"Çubuklar ortalamayı, noktalar P95 değerini gösterir. Hedefler YuNet ölçümlerinden üretildi.")


def speeds(tab,sub):
    v=tab[tab.speed.isin(BINS)]
    z=v.pivot(index="model",columns="speed",values="mean_px").reindex(index=NAMES,columns=BINS)
    count=v.groupby("speed").n.first().reindex(BINS,fill_value=0)
    f,(ax,)=page("05","Hız gruplarına göre ortalama hata",sub)
    f.subplots_adjust(left=.24,right=.925,bottom=.19)
    im=ax.imshow(z,aspect="auto",cmap="YlGnBu",vmin=0)
    ax.set(yticks=np.arange(7),yticklabels=list(NAMES.values()),xticks=np.arange(6),
           xticklabels=[b+f"\nn = {n}" for b,n in zip(BINS,count)])
    for (i,j),v in np.ndenumerate(z.to_numpy()):
        ax.text(j,i,fmt(v) if np.isfinite(v) else "—",ha="center",va="center",
                color="white" if v>im.norm.vmax*.53 else INK)
    f.colorbar(im,ax=ax,pad=.02,fraction=.04,label="Öklid hatası (px)")
    finish(f,"05_speed","Gruplar anlık LK hızına (px/s) göre belirlendi. Az sayıda hızlı kare genelleme için yeterli değildir.")


def traces(pred,sub):
    # Aynı izde 20 ardışık kare. Hata büyüklüğüne bakmadan ortalama hızı en yüksek pencereyi al.
    cuts=(pred.frame_id.diff()!=1)|(pred.track_id.diff()!=0)
    idx=pred.groupby(cuts.cumsum()).speed_px_s.transform(lambda s:s.rolling(20).mean()).idxmax()
    seq=pred.loc[idx-19:idx]
    check(len(seq)==20 and seq.track_id.nunique()==1 and seq.frame_id.diff().dropna().eq(1).all(),"trace")
    seq.to_csv(RESULT/"sequence.csv",index=False)
    f,panels=page("06","Seçilmiş harekette hedef ve tahminler",
        f"İz {seq.track_id.iloc[0]}   •   Kareler {seq.frame_id.iloc[0]}–{seq.frame_id.iloc[-1]}   •   Hedef zamanında görüntü koordinatları",2)
    f.subplots_adjust(top=.676,bottom=.18)
    t=(seq.timestamp_ns-seq.timestamp_ns.iloc[0])/1e6
    for a,k in zip(panels,"xy"):
        for name,style in zip(["velocity_lk","lr_delta","rf_delta_5","lstm"],[":","--","-.","-"]):
            a.plot(t,seq[name+"_"+k],ls=style,color=COLORS[name],lw=1.8,label=NAMES[name])
        a.plot(t,seq["target_"+k],color=INK,marker="o",lw=1,ms=3.3,label="YuNet hedefi")
        a.grid()
        a.set(xlabel="İlk hedef anından süre (ms)",ylabel=k.upper()+" (px)")
    panels[1].invert_yaxis()
    f.legend(*panels[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.52,.79),ncol=5,fontsize=9)
    finish(f,"06_coordinates","Aynı izde ortalama LK hızı en yüksek 20 ardışık doğrulama karesi seçildi. Görüntüde Y aşağı doğru artar.")
    f,(a,)=page("07","Konum hatalarının birikimli dağılımı",sub)
    for name,style in zip(NAMES,[":","--","-.",":","-","--","-"]):
        x=np.sort(pred[name+"_error"])
        a.step(x,np.arange(1,len(x)+1)*100/len(x),where="post",ls=style,lw=2 if name=="lstm" else 1.5,
               color=COLORS[name],label=NAMES[name])
    a.set(xscale="log",ylim=(0,102),xlabel="Hata sınırı (px, logaritmik eksen)",ylabel="Birikimli oran (%)")
    a.grid()
    a.legend(loc="lower right",ncol=2,fontsize=8)
    finish(f,"07_distribution","Dikey eksen, belirtilen hata sınırını aşmayan örneklerin yüzdesidir.")


def main():
    c=read(RESULT/"candidates.csv")
    cfg=json.loads((RESULT/"selection.json").read_bytes())
    pred=read(RESULT/"selected_predictions.csv")
    m=read(RESULT/"comparison.csv")
    selected=m[m.cohort=="selected"]
    sub=f"Seçilen {cfg['window']} karelik pencere   •   Ortak {len(pred)} doğrulama karesi   •   100 ms ufuk"
    histories(c)
    windows(c)
    compare(selected,"04","04_comparison",sub)
    speeds(selected,sub)
    traces(pred,sub)
    compare(m[m.cohort=="common"],"08","08_all_windows",
            f"Üç pencerenin kesişimi   •   Ortak {c.common_n.iloc[0]} doğrulama karesi")


if __name__=="__main__":
    main()
