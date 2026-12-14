"""Doğrulama kümesinin 300 dpi, 2400 × 1520 px şekilleri."""
from itertools import groupby
from math import ceil, dist, floor, log10
from statistics import mean, median

from canvas import Canvas
from evaluation.chronology import BINS, RESULTS
from models.baseline.reference import METHODS
from preprocessing.targets import require, table

INK,GRAY,GRID="172F48","486277","D9E3EC"
COLORS=["365EAB","007D72","B34920","845694"]
NAMES=["Sabit konum","Sabit hız · LK","Sabit hız · YuNet","Kalman"]
X,W=110,1020


def number(v,n=2):
    return f"{v:.{n}f}".replace(".",",")


def page(i,title,subtitle,foot,truth=False):
    c=Canvas()
    c.rect(56,35,38,5,COLORS[1])
    c.text(108,36,f"ŞEKİL {i}     /     DOĞRULAMA     /     100 ms",15,COLORS[1],bold=True)
    c.text(56,77,title,31,INK,bold=True)
    c.text(56,116,subtitle,17,GRAY)
    colors=COLORS+([INK] if truth else [])
    for j,(color,name) in enumerate(zip(colors,NAMES+["Hedef"])):
        x=68+j*(224 if truth else 275)
        c.rect(x,154,25,5,color)
        c.text(x+35,156,name,17,color,bold=True)
    c.line(56,695,1144,695,GRID)
    c.text(56,724,foot,16,GRAY)
    return c


def grid(c,base,top,y0,h,steps):
    def sy(v):
        return y0+h*(top-v)/(top-base)
    for i in range(steps+1):
        v=base+(top-base)*i/steps
        c.line(X,sy(v),X+W,sy(v),GRID)
        c.text(X-12,sy(v),number(v,0 if v==int(v) else 1),15,GRAY,2)
    return sy


def bars(c,groups,values,top,steps,counts=None):
    sy=grid(c,0,top,222,385,steps)
    width=W/len(groups)
    bar=width/5.6
    for j,label in enumerate(groups):
        mid=X+(j+.5)*width
        for k,v in enumerate(values[j]):
            x=mid+(k-1.5)*bar
            c.rect(x-bar*.42,sy(v),bar*.84,sy(0)-sy(v),COLORS[k])
            if counts is None:
                c.text(x,sy(v)-16,number(v),15,INK,1,True)
        c.text(mid,634,label,17,INK,1,True)
        if counts:
            c.text(mid,659,"n = "+str(counts[j]),15,GRAY,1)


def comparison(results,n):
    data={(z["speed"],z["method"]):z for z in results}
    c=page("01","100 ms sonraki konumun tahmin hatası",
           f"Ortak {n} karede Öklid uzaklığı (px). Düşük değer daha iyi uyumu gösterir.",
           "Hedefler gelecek YuNet merkezlerinden elde edildi. Bütün yöntemler aynı karelerde karşılaştırıldı.")
    values=[[data["all",m][key] for m in METHODS] for key in ("mean_px","median_px","p95_px")]
    bars(c,["Ortalama","Medyan","P95"],values,12,6)
    c.save(RESULTS/"01_errors.png")
    c=page("02","Hız arttıkça 100 ms tahmin hatası nasıl değişiyor?",
           "Ortalama Öklid hatası (px)   ·   Hız grubu mevcut Optical Flow hızının büyüklüğüne göre belirlendi.",
           "Yatay eksen px/s cinsindendir. Sınıflar alt sınırı içerir. Son grupta az sayıda ve zamanla ilişkili kare vardır.")
    counts=[data[b,METHODS[0]]["common_n"] for b in BINS]
    values=[[data[b,m]["mean_px"] for m in METHODS] for b in BINS]
    bars(c,["0–5","5–10","10–25","25–50","50–100","≥100"],values,20,5,counts)
    c.save(RESULTS/"02_speed.png")


def distribution(samples):
    c=page("03","Hataların birikimli dağılımı",
           "Dikey eksen, yatay eksendeki hata eşiğini aşmayan karelerin yüzdesini gösterir.",
           "Öklid hatası (px)   ·   Sağ uçtaki büyük hataları da göstermek için yatay eksen logaritmik aralıklıdır.")
    sy=grid(c,0,100,218,392,5)
    def sx(v):
        return X+W*log10(1+v)/log10(51)
    for v in [0,1,2,3,5,8,12,20,30,50]:
        c.text(sx(v),632,v,16,GRAY,1)
        c.line(sx(v),sy(0),sx(v),sy(100),GRID)
    for j,m in enumerate(METHODS):
        pts=sorted(dist(r.target,p[m]) for r,p in samples)
        x,y=X,sy(0)
        for i,v in enumerate(pts,1):
            a,b=sx(v),sy(i*100/len(pts))
            c.line(x,y,a,y,COLORS[j],2.3)
            c.line(a,y,a,b,COLORS[j],2.3)
            x,y=a,b
        c.line(x,y,sx(50),y,COLORS[j],2.3)
    c.save(RESULTS/"03_distribution.png")


def sequences(samples):
    # Yalnızca mevcut hız ve süreklilik ile seç. Hata değerlerine göre seçim yapma.
    windows=[]
    for _,g in groupby(enumerate(samples),lambda a:(a[1][0].track,a[1][0].fid-a[0])):
        run=[s for _,s in g]
        for j in range(0,len(run)-19,20):
            part=run[j:j+20]
            windows.append((mean(r.speed for r,p in part),part))
    fast=max(windows,key=lambda v:v[0])
    mid=median(v for v,_ in windows)
    typical=min((s for s in windows if s[1][0][0].track!=fast[1][0][0].track),
                key=lambda v:abs(v[0]-mid))
    examples=[]
    for label,(speed,seq) in zip(("A","B"),(typical,fast)):
        first=seq[0][0]
        title="Ortanca hıza yakın dizi" if label=="A" else "Yüksek hızlı dizi"
        c=page("04"+label,title+" · hedef ve tahminler",
               f"İz {first.track}   ·   Kareler {first.fid}–{seq[-1][0].fid}   ·   Ortalama hız {number(speed)} px/s",
               "Yatay eksen ilk hedef anından itibaren geçen süredir (ms). Dikey eksenler görüntü koordinatlarıdır.",True)
        duration=(seq[-1][0].ns-first.ns)/1e6
        examples.append((label,first.track,first.fid,seq[-1][0].fid,duration,speed))
        for axis in (0,1):
            points=[(r.ns-first.ns,[p[m][axis] for m in METHODS]+[r.target[axis]]) for r,p in seq]
            values=[x for _,v in points for x in v]
            lo=floor(min(values))-1
            hi=lo+4*ceil((max(values)+1-lo)/4)
            y0=219+axis*239
            sy=grid(c,lo,hi,y0,161,4)
            c.text(60,y0-20,"XY"[axis]+" (px)",16,INK,bold=True)
            for t in range(0,int(duration)+1,100):
                c.text(X+t/duration*W,y0+181,t,14,GRAY,1)
            for j,color in enumerate(COLORS+[INK]):
                old=None
                for ns,v in points:
                    x,y=X+W*ns/1e6/duration,sy(v[j])
                    if old:
                        c.line(*old,x,y,color,2.6 if j==4 else 2)
                    if j==4:
                        c.rect(x-3,y-3,6,6,color)
                    old=x,y
        c.save(RESULTS/("04"+label+"_sequence.png"))
    table(RESULTS/"sequences.csv",["example","track_id","first","last","duration_ms","mean_speed"],examples)


def tail(samples):
    c=page("05","En büyük hatalar hangi hızlarda görülüyor?",
           "Her yöntem için en yüksek 20 Öklid hatası (px). Lejantın altında en büyük hatanın kare kimliği yer alır.",
           "Yatay eksen LK hız büyüklüğüdür (px/s). Bu seçilmiş uç örneklerin dağılımı genel hata oranını vermez.")
    sy=grid(c,0,50,217,399,5)
    limit=ceil(max(r.speed for r,p in samples)/100)*100
    for v in range(0,limit+1,50):
        c.text(X+W*v/limit,639,v,16,GRAY,1)
    summary=[]
    for i,m in enumerate(METHODS):
        top=sorted(samples,key=lambda s:dist(s[0].target,s[1][m]),reverse=True)[:20]
        for j,(r,p) in enumerate(top):
            x,y=X+W*r.speed/limit,sy(dist(r.target,p[m]))
            c.rect(x-4,y-4,8,8,COLORS[i])
            if j==0:
                c.text(103+i*275,184,f"Kare {r.fid}",15,COLORS[i],bold=True)
        summary.append([m,len({r.track for r,p in top}),median(r.speed for r,p in top),
                        sum(r.speed>=50 for r,p in top),top[0][0].fid,top[0][0].track])
    table(RESULTS/"tail_summary.csv",["method","tracks","median_speed","speed_ge_50","max_frame","max_track"],summary)
    c.save(RESULTS/"05_tail.png")


def render(samples,results):
    require(all(r.part=="validation" for r,p in samples) and
            all(row["part"]=="validation" for row in results),"validation only")
    comparison(results,len(samples))
    distribution(samples)
    sequences(samples)
    tail(samples)
