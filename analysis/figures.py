"""Tek deneye ait şekiller. Konumlarda Y ekseni kamera görüntüsü gibi aşağı artar."""
from collections import Counter, defaultdict
from bisect import bisect_right
from math import log10, floor, ceil
from preprocessing.targets import EDA, table
from canvas import Canvas

NAVY,TEAL,BLUE,RUST,GRID,GRAY="172F48","007D79","285EA9","B94926","DBE4EB","506679"
X,W=110,1010


def fmt(x):
    return f"{x:,}".replace(","," ").replace(".",",")


def page(no,title,subtitle,foot):
    c=Canvas()
    c.rect(56,35,38,5,TEAL)
    c.text(108,36,f"ŞEKİL {no:02d}     /     DOĞAL MASA BAŞI HAREKETİ",15,TEAL,bold=True)
    c.text(56,80,title,32,NAVY,bold=True)
    c.text(57,122,subtitle,18)
    c.line(56,697,1144,697,GRID)
    c.text(56,724,foot,16)
    return c


def grid(c,y,h,low,high,ticks,xlabels,unit,reverse=False):
    def sy(v):
        frac=(v-low)/(high-low)
        return y+h*(frac if reverse else 1-frac)
    c.text(X,y-24,unit,17,NAVY,bold=True)
    for t in ticks:
        c.text(X-13,sy(t),fmt(t),16,GRAY,2)
        c.line(X,sy(t),X+W,sy(t),GRID)
    for pos,txt in xlabels:
        c.text(X+pos*W,y+h+20,txt,16,GRAY,1)
    return sy


def save(c,name):
    c.save(EDA/(name+".png"))


def detection(rows):
    c=page(1,"Yüz algılama oranı zaman içinde nasıl değişti?",
           "Her sütun 10 saniyelik bir aralıktaki yüz algılanan kare yüzdesini gösterir.",
           "Payda, aralıktaki tüm karelerdir. Kesikli çizgi deney ortalamasını gösterir. Süre dakika cinsindendir.")
    bins=Counter()
    faces=Counter()
    for r in rows:
        k=(r.timestamp_ns-rows[0].timestamp_ns)//10_000_000_000
        bins[k]+=1
        faces[k]+=r.face_detected
    table(EDA/"detection_10s.csv",["start_s","frames","detected","percent"],
          ((10*k,bins[k],faces[k],100*faces[k]/bins[k]) for k in sorted(bins)))
    sy=grid(c,207,425,0,100,range(0,101,20),[(i/60,str(i)) for i in range(0,61,5)],"Yüz algılama (%)")
    for k,n in bins.items():
        p=100*faces[k]/n
        c.rect(X+k*W/360,sy(p),W/360,sy(0)-sy(p),TEAL)
    avg=100*sum(faces.values())/len(rows)
    for dx in range(0,W,14):
        c.line(X+dx,sy(avg),X+dx+8,sy(avg),RUST,2)
    c.text(1120,180,"Ortalama  %"+fmt(round(avg,2)),17,RUST,2,True)
    save(c,"01_algilama")


def missing(info):
    c=page(2,"Ölçüm eksikleri aynı sütunlarda toplanıyor",
           "47 ham sütun, eksik hücre sayısına göre gruplandı. Her sütun için payda 90 000 karedir.",
           "Boş değerler sıfıra dönüştürülmedi. Her yeni bölümün ilk karesinde bölüm içi zaman farkı boştur.")
    groups=defaultdict(list)
    for k,v in info["missing"].items():
        groups[v].append(k)
    titles={36991:"YuNet merkezi, kutu ve güven",22610:"Hareket, hız ve Kalman ön tahmini",
            21973:"Takip kimliği, konum ve Kalman durumu",12:"Bölüm içi zaman farkı",0:"Eksiksiz alanlar"}
    for i,(n,keys) in enumerate(sorted(groups.items(),reverse=True)):
        y=192+96*i
        c.text(60,y,f"{titles.get(n,keys[0])}   ·   {len(keys)} sütun",19,NAVY,bold=True)
        c.text(60,y+29,(", ".join(keys[:4])+(" …" if len(keys)>4 else "")),15)
        c.rect(524,y+1,425,20,"E9EFF3")
        if n:
            c.rect(524,y+1,max(1,425*n/45000),20,TEAL)
        c.text(1138,y+10,f"{fmt(n)}    %{fmt(round(n/900,3))}",18,NAVY,2,True)
    save(c,"02_eksikler")


def coordinates(rows):
    c=page(3,"Tekil YuNet merkezlerinin zaman içindeki konumu",
           "Noktalar doğrudan tek yüz ölçümleridir. Kesintilerde konum üretilmedi.",
           "Yatay eksen dakika cinsindendir. Görüntünün sol üst köşesi başlangıç noktasıdır.")
    for i,(key,limit,clr) in enumerate([("face_x",640,BLUE),("face_y",480,TEAL)]):
        sy=grid(c,190+i*265,183,0,limit,range(0,limit+1,limit//4),
                [(j/60,j) for j in range(0,61,5)],"XY"[i]+" (px)",i==1)
        # Aynı ekran pikseline denk gelen ölçümler bir kez çizilir.
        dots={(round((r.timestamp_ns-rows[0].timestamp_ns)/3.6e12*W*2)/2,
               round(sy(getattr(r,key))*2)/2) for r in rows if r.face_count==1}
        for dx,y in dots:
            c.rect(X+dx,y,1.55,1.55,clr)
    save(c,"03_konum_zaman")


def density(rows):
    c=page(4,"Yüz merkezleri görüntünün hangi bölgesinde?",
           "640 × 480 piksel görüntü alanı   ·   4 × 4 piksel hücreler   ·   Yalnızca tekil YuNet ölçümleri",
           "Renkler hücre başına kare sayısını gösterir. Görüntü koordinatlarında Y ekseni aşağı doğru artar.")
    counts=Counter((int(r.face_x//4),int(r.face_y//4)) for r in rows if r.face_count==1)
    palette=["D3E3F0","9FC9DA","52ACB5","128587","20547D","152948"]
    c.rect(131,172,640,480,"F6F8FA")
    for x in range(0,641,80):
        c.line(131+x,172,131+x,652,GRID)
        c.text(131+x,671,x,15,GRAY,1)
    for y in range(0,481,80):
        c.line(131,172+y,771,172+y,GRID)
        c.text(116,172+y,y,15,GRAY,2)
    for (x,y),n in counts.items():
        c.rect(131+x*4,172+y*4,4,4,palette[bisect_right([3,10,30,100,300],n)])
    c.text(862,219,"Kare / hücre",20,NAVY,bold=True)
    for i,label in enumerate(["1–2","3–9","10–29","30–99","100–299","300 ve üzeri"]):
        c.rect(862,260+44*i,36,23,palette[i])
        c.text(916,271+44*i,label,17)
    c.text(862,564,"Tekil ölçüm sayısı",17)
    c.text(862,603,fmt(sum(counts.values())),28,NAVY,bold=True)
    c.text(798,671,"X",15,NAVY,bold=True)
    c.text(69,172,"Y",15,NAVY,bold=True)
    save(c,"04_konum_yogunluk")


def velocities(rows):
    c=page(5,"Optical Flow hız bileşenlerinin dağılımı",
           "Her eksende 2 px/s genişliğinde sınıflar. En solda −50 altı, en sağda 50 ve üzeri değerler toplandı.",
           "Dikey eksen kare sayısını logaritmik ölçekte gösterir. Hızı eksik kareler dağılıma katılmadı.")
    data=[]
    for i,key in enumerate(["velocity_x","velocity_y"]):
        bins=Counter(max(0,min(51,floor(getattr(r,key)/2)+26)) for r in rows if getattr(r,key)!=None)
        y=191+i*267
        c.text(X,y-23,f"V{'xy'[i]} (px/s)     ·     n = {fmt(sum(bins.values()))}",17,NAVY,bold=True)
        for exp in range(5):
            level=y+183-36*exp
            c.line(X,level,X+W,level,GRID)
            c.text(X-12,level,fmt(10**exp),15,GRAY,2)
        for j in range(52):
            n=bins[j]
            data.append([key,j,"" if not j else 2*(j-26),"" if j==51 else 2*(j-25),n])
            if n:
                h=max(1.4,36*log10(n))
                c.rect(X+j*W/52,y+183-h,W/52-1,h,(BLUE,TEAL)[i] if 0<j<51 else RUST)
        for v in range(-40,41,10):
            c.text(X+(v/2+26)*W/52,y+203,v,16,GRAY,1)
        c.text(X,y+203,"<−50",15,RUST,1)
        c.text(X+W,y+203,"≥50",15,RUST,1)
    table(EDA/"velocity_bins.csv",["axis","bin","min","max_exclusive","frames"],data)
    save(c,"05_hiz_histogramlari")


def comparison(rows,tracks):
    # En uzun izin ilk 10 saniyesi. Örneği hata büyüklüğüne göre seçme.
    tid,first,*_=max(tracks,key=lambda t:t[4])
    start=next(r.timestamp_ns for r in rows if r.frame_id==first)
    part=[r for r in rows if r.track_id==tid and 0<=r.timestamp_ns-start<=10**10]
    c=page(6,"YuNet, Optical Flow ve Kalman konumları",
           f"En uzun izin ilk 10 saniyesi   ·   Takip kimliği {tid}   ·   İlk kare {first}",
           "Yatay eksen iz başlangıcından itibaren saniyedir. Kalman eğrisi mevcut filtrelenmiş konumu gösterir.")
    for j,(label,clr) in enumerate([("YuNet",BLUE),("Optical Flow",RUST),("Kalman",TEAL)]):
        x=635+j*176
        c.rect(x,148,23,4,clr)
        c.text(x+32,149,label,16,clr,bold=True)
    for i,axis in enumerate("xy"):
        keys=[f"{k}_{axis}" for k in ("face","track","kf")]
        vals=[getattr(r,k) for r in part for k in keys if getattr(r,k) is not None]
        step=max(2,ceil((max(vals)-min(vals)+2)/4))
        lo=floor(min(vals))-1
        sy=grid(c,205+i*260,173,lo,lo+4*step,[lo+k*step for k in range(5)],
                [(j/10,j) for j in range(11)],axis.upper()+" (px)",bool(i))
        for key,clr in zip(keys,[BLUE,RUST,TEAL]):
            old=None
            for r in part:
                v=getattr(r,key)
                if v is None:
                    old=None
                    continue
                x,y=X+(r.timestamp_ns-start)*W/1e10,sy(v)
                if key.startswith("face"):
                    c.rect(x-1.6,y-1.6,3.2,3.2,clr)
                elif old:
                    c.line(*old,x,y,clr,2.25)
                old=x,y
    save(c,"06_yontemler")


def timings(summary):
    c=page(7,"İşlem sürelerinin dağılımı",
           "Çizgi P5–P95 aralığını, kutu orta %50’yi, turuncu işaret medyanı gösterir. Süreler milisaniyedir.",
           "Her satır 90 000 kareyi kapsar. Kayıt hazırlığına CSV yazımı dahil değildir. Yatay ölçek logaritmiktir.")
    keys=["queue_wait","yunet_inference","tracking","kalman","processing","recording"]
    labels=["FIFO bekleme","YuNet","Optical Flow","Kalman","İşleme toplamı","Kayıt hazırlığı"]
    def sx(v):
        return 268+(log10(v)+2)*171
    for v in [.01,.03,.1,.3,1,3,10,30]:
        x=sx(v)
        c.line(x,194,x,628,GRID)
        c.text(x,651,fmt(v),16,GRAY,1)
    c.text(1115,175,"Medyan (ms)",16,GRAY,2,True)
    for i,(key,label) in enumerate(zip(keys,labels)):
        s=summary["stats"][key+"_ms"]
        y=229+i*73
        c.text(60,y,label,18,NAVY,bold=True)
        c.line(sx(s["p05"]),y,sx(s["p95"]),y,TEAL,3)
        c.rect(sx(s["p25"]),y-12,max(1,sx(s["p75"])-sx(s["p25"])),24,TEAL)
        c.line(sx(s["median"]),y-17,sx(s["median"]),y+17,RUST,4)
        c.text(1115,y,fmt(round(s["median"],3)),18,NAVY,2)
    save(c,"07_islem_sureleri")


def durations(tracks):
    c=page(8,"Kesintisiz takip sürelerinin dağılımı",
           "Her takip kimliği bir gözlem. Süre, son ve ilk karenin monotonik zaman farkıdır.",
           "Sınıfların alt sınırı dahildir. Tek karelik izlerin süresi 0 saniyedir. Yatay eksen saniye cinsindendir.")
    edges=[.5,1,2,5,10,20,60]
    counts=Counter(bisect_right(edges,t[4]) for t in tracks)
    labels=["0–0,5","0,5–1","1–2","2–5","5–10","10–20","20–60","≥60"]
    top=(max(counts.values())//50+1)*50
    sy=grid(c,213,414,0,top,range(0,top+1,50),[((i+.5)/8,v) for i,v in enumerate(labels)],"İz sayısı")
    for i in range(8):
        x=X+(i+.5)*W/8
        c.rect(x-42,sy(counts[i]),84,sy(0)-sy(counts[i]),TEAL)
        c.text(x,sy(counts[i])-17,counts[i],18,NAVY,1,True)
    save(c,"08_takip_sureleri")


def render(rows,info,tracks,summary):
    EDA.mkdir(exist_ok=True)
    detection(rows)
    missing(info)
    coordinates(rows)
    density(rows)
    velocities(rows)
    comparison(rows,tracks)
    timings(summary)
    durations(tracks)
