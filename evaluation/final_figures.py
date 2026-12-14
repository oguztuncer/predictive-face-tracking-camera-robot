"""Sabit değerlendirme tablolarından yayın grafikleri. Model veya eşik seçmez."""
from pathlib import Path
import os
import tempfile

import numpy as np
import pandas as pd

cache = tempfile.TemporaryDirectory()
os.environ["MPLCONFIGDIR"] = cache.name
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import PercentFormatter

OUT = Path(__file__).resolve().parents[1] / "results/final_evaluation"
NAMES = dict(position="Sabit konum", velocity_lk="CV Optical Flow", velocity_yunet="CV YuNet",
             kalman="Kalman", lr_delta="LR Delta", rf_delta_5="RF Delta", lstm="LSTM", hybrid="Hibrit")
BINS = ["0-5", "5-10", "10-25", "25-50", "50-100", "100+"]
LABELS = ["0–5", "5–10", "10–25", "25–50", "50–100", "≥100"]
NAVY, TEAL, ORANGE = "#15324B", "#00776D", "#BF491C"
COLOR = dict(zip(NAMES, ["#5C7084", "#3371B4", "#974877", "#88672C", ORANGE, "#629045", "#6547AD", TEAL]))
plt.rcParams.update({"font.size": 11, "text.color": NAVY, "axes.labelcolor": NAVY,
                     "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#B5C1C9", "axes.axisbelow": True, "legend.frameon": False})


def read(table):
    return pd.read_csv(OUT / (table + ".csv"))


def finish(fig, name, title, note):
    fig.suptitle(title, fontsize=16, fontweight="bold", x=.02, ha="left", y=.98)
    fig.text(.02, .02, note, fontsize=10)
    fig.tight_layout(rect=(0, .065, 1, .93), pad=1.2)
    fig.savefig(OUT / (name + ".png"), dpi=300, facecolor="white")
    plt.close(fig)


def comparisons(cohort, test, validation, rows):
    methods = [m for m in NAMES if cohort == "A" or m != "lstm"]
    colors = [COLOR[m] for m in methods]
    names = [NAMES[m] for m in methods]
    tab = test[test.cohort == cohort]
    total = tab[tab.speed == "all"].set_index("model").loc[methods]
    val = validation[(validation.cohort == cohort) & (validation.speed == "all")].set_index("model").loc[methods]
    title = f"Test {cohort}  ·  {len(rows)} kare, {rows.track_id.nunique()} iz"
    for i, panels, heading, note in [
        ("01", [(total.mean_px, "Ortalama"), (total.p95_px, "95. yüzdelik")],
         title, "Öklid konum hatası (px)   /   Düşük değer daha iyi   /   Tahmin ufku 100 ms"),
        ("03", [(val.mean_px, f"Doğrulama · {val.n.iloc[0]} kare"), (total.mean_px, f"Test · {len(rows)} kare")],
         f"Ortalama Öklid hatası (px)  ·  {cohort}",
         "Dönemler farklı örnekler içerir. Yöntemler yalnızca kendi paneli içinde karşılaştırılır.")]:
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        for ax, (data, label) in zip(axes, panels):
            bars = ax.barh(names, data, color=colors, height=.62)
            ax.bar_label(bars, fmt="%.3f", padding=4)
            ax.set_xlim(0, data.max()*1.23)
            ax.invert_yaxis()
            ax.set_title(label, loc="left")
            ax.grid(axis="x", alpha=.22)
        finish(fig, i+"_"+cohort, heading, note)

    fig, ax = plt.subplots(figsize=(11, 6.6))
    grid = tab.pivot(index="model", columns="speed", values="mean_px").loc[methods, BINS]
    count = tab[tab.model == "hybrid"].set_index("speed").loc[BINS]
    im = ax.imshow(grid, cmap="Blues", norm=LogNorm(1, 30), aspect="auto")
    ax.set_xticks(range(6), [f"{x}\n{n} / {t}" for x,n,t in zip(LABELS,count.n,count.tracks)])
    ax.set_yticks(range(len(methods)), names)
    for (i,j), value in np.ndenumerate(grid.values):
        ax.text(j, i, f"{value:.3f}", ha="center", va="center",
                color="white" if im.norm(value) > .59 else NAVY,
                weight="bold" if value == grid.iloc[:,j].min() else "normal")
    finish(fig, "02_"+cohort, title+"  ·  Hıza göre ortalama hata (px)",
           "Optical Flow hızı (px/s) ve kare / iz sayısı   ·   Koyu ton yüksek hatayı gösterir (log ölçek). Kalın sayı sütun minimumudur.")

    fig, ax = plt.subplots(figsize=(11, 6))
    for m in methods:
        x = np.sort(rows[m+"_error"].to_numpy())
        ax.step(x, np.arange(1,len(x)+1)/len(x), where="post", label=NAMES[m],
                lw=2.3 if m in ("lstm","hybrid") else 1.5, color=COLOR[m])
    ax.set(xscale="log", xlabel="Öklid hatası (px, log ölçek)", ylabel="Birikimli kare oranı", ylim=(0,1.02))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=.22)
    ax.legend(loc="lower right", ncol=2)
    finish(fig, "04_"+cohort, title+"  ·  Hata dağılımları",
           "Bir eğrinin yüksekliği, yatay eksendeki hata sınırını aşmayan karelerin oranıdır.")


def usage(rows):
    coverage = read("test_coverage")
    data = coverage[coverage.speed == "all"].set_index("model").loc[list(NAMES)]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    bars = ax.barh(list(NAMES.values()), data.fraction, color=list(COLOR.values()), height=.58)
    ax.invert_yaxis()
    ax.set_xlim(0,1.24)
    ax.set_xticks(np.arange(0,1.1,.2))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.bar_label(bars, [f"{n}  ({v:.2%})" for n,v in zip(data.available,data.fraction)], padding=5)
    finish(fig, "05_coverage", "Tahmin kapsamı  ·  Test", f"Payda, kronolojik testteki {len(rows)} ortak karedir. A kümesi LSTM penceresi olan karelerden oluşur.")
    r = read("test_routing").pivot(index="speed", columns="route", values="n").loc[["all"]+BINS]
    fig, ax = plt.subplots(figsize=(11,6))
    left = np.zeros(len(r))
    for route,label,c in [("lstm","LSTM",TEAL), ("lr_speed","LR · hız ≥ 10",ORANGE), ("lr_no_window","LR · pencere yok","#63778B")]:
        ratio = r[route]/r.sum(axis=1)
        bars = ax.barh(["Tümü"]+LABELS,ratio,left=left,color=c,label=label,height=.67)
        ax.bar_label(bars,labels=[str(n) if n else "" for n in r[route]],label_type="center",color="white",weight="bold",fontsize=10)
        left += ratio.to_numpy()
    ax.invert_yaxis()
    ax.set(xlim=(0,1),ylabel="Hız (px/s)")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=3)
    finish(fig, "06_routes", "Hibritin model seçimi  ·  Test", "Her satır kendi içinde %100’dür. Sayılar kare adetleridir. Geçmişi eksik olan her kare pencere yok grubundadır.")


def sequences(a):
    # Protokol gereği örnek seçiminde hedefler veya hatalar kullanılmaz.
    cuts = (a.frame_id.diff().ne(1) | a.track_id.diff().ne(0)).cumsum()
    blocks = [g.iloc[i:i+12] for _,g in a.groupby(cuts) for i in range(0,len(g)-11,12)]
    speed = lambda g: g.speed_px_s.mean()
    fast = max(blocks,key=speed)
    median = np.median([speed(g) for g in blocks])
    typical = min((g for g in blocks if g.track_id.iloc[0] != fast.track_id.iloc[0]),
                  key=lambda g: abs(speed(g)-median))
    pd.concat([fast.assign(block="fast"), typical.assign(block="median")]).to_csv(OUT/"sequences.csv", index=False)
    fig, axes = plt.subplots(2,2,figsize=(12,7.2))
    for col,g in enumerate([fast, typical]):
        t = (g.timestamp_ns-g.timestamp_ns.iloc[0])/1e6
        for j,dim in enumerate("xy"):
            ax = axes[j,col]
            for m,style,c,label in [("target","o-",NAVY,"YuNet hedefi"),("lr_delta","--",ORANGE,"LR Delta"),
                                     ("lstm",":",COLOR["lstm"],"LSTM"),("hybrid","s-",TEAL,"Hibrit")]:
                ax.plot(t,g[m+"_"+dim],style,color=c,label=label,markersize=4,lw=1.7,
                        markerfacecolor="white",alpha=.8 if m=="hybrid" else 1)
            ax.set_ylabel(dim.upper()+" (px)")
            ax.grid(alpha=.22)
            if j==0:
                ax.set_title(f"İz {g.track_id.iloc[0]}  ·  Ort. hız {speed(g):.1f} px/s")
            else:
                ax.set_xlabel("Tahminin yapıldığı an (ms)")
    axes[0,0].legend(ncol=4,fontsize=9,loc="lower left",bbox_to_anchor=(0,1.1))
    finish(fig,"07_sequences","100 ms sonraki hedef ve tahminler  ·  Test A",
           "Kesintisiz 12 karelik bloklar arasından en hızlı blok ve başka bir izden medyan hıza en yakın blok seçildi. Hibrit seçtiği modelle çakışır.")


if __name__ == "__main__":
    rows = read("test_predictions")
    a = rows.loc[rows.window_ok]
    for label, subset in [("A",a), ("B", rows)]:
        comparisons(label, read("test_metrics"), read("validation_metrics"), subset)
    usage(rows)
    sequences(a)
    print("PNG", len(list(OUT.glob("*.png"))))
