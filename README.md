# Makine Öğrenmesi ve Derin Öğrenme ile İki Eksenli Kamera Robotunda Öngörülü Yüz Takibi

*Predictive Face Tracking for a Two-Axis Camera Robot Using Machine Learning and Deep Learning*

Bir yüzün son birkaç karedeki konumu ve hızı biliniyorsa, **100 ms sonra yüz merkezi hangi pikselde olacak?** Bu proje, kendi fiziksel kamera robotumuzdan topladığımız verilerle sekiz tahmin yöntemini karşılaştırır.

Geçerli beş karelik geçmişte LSTM en düşük ortalama hatayı verdi. Geçmişin eksik olduğu örnekleri de kapsayan karşılaştırmada uyarlanabilir hibrit yöntem 6.514 karenin tamamında tahmin üretti. Aynı karelerde ortalama hatayı Optical Flow tabanlı sabit hız yöntemine göre **%9,22** azalttı.

[Kurulum](#kurulum-ve-çalıştırma) · [Nihai test](#nihai-test-sonuçları) · [Veri sözlüğü](docs/data_dictionary.csv) · [Akademik özet](docs/AKADEMIK_OZET.md)

## Proje amacı ve problem tanımı

Görüntünün alınması, işlenmesi ve olası bir kontrol komutunun uygulanması zaman alır. Araştırma sorusu, geçmiş ölçümlerle kısa vadeli hareketi öngörmenin son ölçülen konumu korumaya kıyasla ne kadar yarar sağladığıdır. Çıktı, orijinal görüntü düzleminde iki sürekli koordinattır. Kimlik tanıma yapılmaz.

100 ms deney için seçilen tahmin ufkudur. Fiziksel sistemin uçtan uca gecikmesi bu çalışmada ölçülmedi.

## Kamera robotu ve donanım altyapısı

| Bileşen | Deneydeki görev |
|---|---|
| XIAO ESP32-S3 Sense | Kamera görüntüsünü JPEG biçiminde üretir ve RTP paketleriyle gönderir. |
| Bağımsız kablosuz bağlantı | ESP32 ve Raspberry Pi arasında RTP/JPEG verisini UDP üzerinden taşır. |
| Raspberry Pi | Kareleri birleştirir, YuNet, Lucas–Kanade ve Kalman işlemlerini yürütür, oturumları kaydeder. |
| İki eksenli mekanik platform | Kamera sabit tutuldu. Servo motorlarının güç beslemesi fiziksel olarak izole edildi. |
| Windows bilgisayar | Ethernet üzerinden aktarılan kayıtların analizinde, eğitimde ve nihai değerlendirmede kullanıldı. |

**Deney kapsamı** sabit kameranın karşısında doğal olarak hareket eden bir katılımcıdır. Eğitilmiş tahmin modelleri Raspberry Pi’ye entegre edilmedi. Fiziksel servo takibi veya kapalı çevrim kontrol başarımı doğrulanmadı.

## Veri toplama yöntemi

1. Alıcı RTP/JPEG paketlerinden kareyi oluşturur. Kare numarası, monotonik zaman damgası ve JPEG baytları birlikte sınırlı FIFO kuyruğuna girer.
2. YuNet, 320 × 320 giriş ve 0,65 güven eşiğiyle yüz arar. Ölçümler 640 × 480 kaynak görüntüye dönüştürülür.
3. Piramidal Lucas–Kanade optik akışı, izlenen noktaların hareketinden piksel/saniye cinsinden hız hesaplar. Kalman filtresi tekil YuNet ölçümüyle güncellenir.
4. Kaydedici her aşamada kare kimliği ve zamanı eşleştirir. Her işlenen kare için tek CSV satırı ve yeniden sıkıştırılmamış JPEG kaydedilir. Algılama kayıpları ve belirsizlikler korunur.

Alıcı zamanı son RTP paketinin alınmasına aittir. Kamera sensörünün pozlama anı bilinmez. İlk üç aşama boyunca kullanılan aynı kare anahtarı veri ve görüntü eşleşmesini sağlar.

## Veri seti özellikleri

Veri setini kendi fiziksel kamera robotumuzla, masa başındaki doğal hareketler sırasında oluşturduk. Beşer dakikalık 12 kayıt bölümü aynı bir saatlik deneyin parçalarıdır.

| Özellik | Değer |
|---|---:|
| Toplam kare | 90.000 |
| Ortalama kare aralığı | 40,000 ms |
| Tek yüz algılanan kare | 53.009 (%58,90) |
| Yüz bulunamayan kare | 36.984 (%41,09) |
| Birden fazla yüz bulunan kare | 7 |
| Geçerli gelecek koordinatı çifti | 49.738 |
| Geçerli hedef ve eksiksiz dokuz girdi | 45.959 |

Bu depoda yüz görüntüleri, oturum kayıtları, kare bazlı ölçümler ve bireysel hareket dizileri paylaşılmaz. [Veri toplama ve CSV şeması](docs/VERI.md) dosyası sütunları, birimleri, eksik değerleri ve hedef üretimini açıklar.

## Veri ön işleme

- Bölümler tamsayı nanosaniye zamanlarına göre birleştirilir. Bölüm geçişinde zaman ve takip sürekliliği denetlenir.
- Hedef zamanı, mevcut zamana 100.000.000 ns eklenerek bulunur. Bu zamanı çevreleyen iki geçerli tekil YuNet ölçümü arasında doğrusal interpolasyon yapılır. Dayanak aralığı en fazla 80 ms’dir.
- Ekstrapolasyon yapılmaz. İz değişimi, takip kaybı ve çoklu yüz belirsizliği üzerinden hedef oluşturulmaz. Eksik koordinatlar boş kalır.
- Gelecek ölçümleri, interpolasyon dayanakları ve Kalman gelecek tahminleri öğrenilen modellerin girdilerine girmez.

**Girdi sırası** tüm öğrenilen modellerde aynıdır.

```text
run_dt_ms, face_x, face_y, bbox_w, bbox_h, yunet_confidence,
velocity_x, velocity_y, flow_points
```

## Klasik tahmin yöntemleri

| Yöntem | 100 ms sonrası için hesap |
|---|---|
| Constant Position | Son tekil YuNet merkezini korur. |
| CV Optical Flow | Güncel merkeze 0,1 saniye ile çarpılmış optik akış hızını ekler. |
| CV YuNet | Aynı izde 640 ms içindeki geçmiş YuNet ölçümünden nedensel hız hesaplar. |
| Kalman filtresi | Konum ve hızdan oluşan dört durumlu sabit hız modeliyle kaydedilmiş tahmini kullanır. |

## Makine öğrenmesi modelleri

Linear Regression ve Random Forest, doğrudan koordinat ve konum değişimi hedefleriyle karşılaştırıldı. Nihai modeller iki eksendeki değişimi tahmin eder. Piksel tahmini için değişim mevcut yüz merkezine eklenir.

Linear Regression eğitimde öğrenilen standartlaştırmayı kullanır. Seçilen Random Forest 100 ağaç, 16 maksimum derinlik ve yaprak başına en az 10 örnek kullanır.

## LSTM mimarisi

```text
5 kare × 9 girdi → LSTM(32) → son zaman adımı → Dense(16) → ReLU → Linear(2)
```

Tek yönlü model 6.066 eğitilebilir parametre içerir. Beş, on ve on beş karelik geçmişler, hepsinin kullanılabildiği 1.412 doğrulama örneğinde karşılaştırıldı. Beş kare seçildi. Geçmiş tam zaman dizisinden oluşturulur. Aynı izdeki geçerli beş ardışık kare gerekir. Eksik ölçüm içeren karelerin üzerinden atlanmaz.

Adam, 0,001 öğrenme oranı, MSE kaybı, 128 örneklik mini yığın, en çok 40 dönem ve 5 dönemlik erken durdurma kullanıldı. En iyi ağırlıklar 21. dönemde kaydedildi. [Pencere karşılaştırması](docs/results/lstm_candidates.csv)

## Adaptive Hybrid Prediction yöntemi

Hız, mevcut optik akışın yatay ve dikey bileşenlerinin Öklid normudur. Doğrulamada 5, 10, 25 ve 50 px/s eşikleri karşılaştırıldı. 3.159 ortak örnekte en düşük ortalama konum hatasını **10 px/s** verdi.

| Durum | Seçim | Test kareleri |
|---|---|---:|
| Geçerli geçmiş, hız < 10 px/s | LSTM | 3.900 |
| Geçerli geçmiş, hız ≥ 10 px/s | Linear Regression Delta | 1.173 |
| Geçmiş eksik, güncel girdiler geçerli | Linear Regression Delta | 1.441 |
| Güncel girdiler geçersiz | Tahmin yok | 0 |

![Hız gruplarında hibrit modelin kararları ve kare sayıları](docs/figures/06_routes.png)

## Eğitim ve değerlendirme yaklaşımı

Kayıt süresi kronolojik olarak %70 eğitim, %15 doğrulama ve %15 test şeklinde ayrıldı. Her sınırın iki tarafında birer saniye tampon kullanıldı. Geçmiş pencereleri ve hedef dayanakları aynı bölümde tutuldu. Normalizasyon parametreleri yalnızca eğitim verisinden öğrenildi.

| Ortak örnekler | Eğitim | Doğrulama | Test |
|---|---:|---:|---:|
| Anlık girdiler ve klasik referanslar | 36.052 | 3.159 | 6.514 |
| Beş karelik LSTM penceresi de geçerli | 31.887 | 2.278 | 5.073 |

Model ayarları, ölçekleyiciler, hibrit eşik, dosya özetleri ve değerlendirme kuralları test açılmadan önce sabitlendi. Test sonucu üzerinden yeniden seçim yapılmadı.

## Nihai test sonuçları

Tabloların her satırı, ilgili tablodaki aynı kareler üzerinde hesaplandı. A ve B farklı örnek gruplarıdır. Yöntem sıralamaları her tablo içinde yorumlanmalıdır. Hatalar iki boyutlu Öklid uzaklığıdır ve piksel cinsindendir. P95, hataların %95’ini kapsayan üst sınırı gösterir.

### A · Geçerli geçmiş bulunan 5.073 kare ve 65 iz

| Yöntem | Ortalama | Medyan | P95 | Maksimum | ≥50 px/s ort. |
|---|---:|---:|---:|---:|---:|
| Sabit konum | 2,043 | 1,558 | 5,125 | 28,049 | 8,308 |
| CV Optical Flow | 1,899 | 1,535 | 4,492 | 31,013 | 5,671 |
| CV YuNet | 2,258 | 1,755 | 5,405 | 28,220 | 8,145 |
| Kalman filtresi | 2,462 | 1,643 | 6,582 | 45,748 | 16,357 |
| Linear Regression Delta | 1,857 | 1,512 | 4,349 | 22,473 | 4,981 |
| Random Forest Delta | 1,874 | 1,524 | 4,372 | **19,786** | 5,019 |
| LSTM | **1,678** | 1,338 | **3,955** | 20,540 | 5,488 |
| Uyarlanabilir hibrit | 1,685 | **1,338** | 4,063 | 22,473 | 4,981 |

LSTM ortalama ve P95 hatalarında ilk sıradadır. Hibrit yöntem bu örneklerde LSTM’nin ortalama hatasını iyileştiremedi.

![Sekiz yöntemin geçerli geçmişte ortalama ve P95 test hataları](docs/figures/01_A.png)

### B · Tam ortak havuzdaki 6.514 kare ve 83 iz

| Yöntem | Ortalama | Medyan | P95 | Maksimum | ≥50 px/s ort. |
|---|---:|---:|---:|---:|---:|
| Sabit konum | 2,019 | 1,574 | 4,875 | 28,049 | 7,847 |
| CV Optical Flow | 1,892 | 1,555 | 4,352 | 31,013 | 5,598 |
| CV YuNet | 2,273 | 1,792 | 5,392 | 28,220 | 7,775 |
| Kalman filtresi | 2,377 | 1,652 | 6,194 | 45,748 | 15,331 |
| Linear Regression Delta | 1,852 | 1,532 | 4,286 | 22,473 | 4,835 |
| Random Forest Delta | 1,864 | 1,549 | 4,278 | **19,786** | 4,838 |
| Uyarlanabilir hibrit | **1,718** | **1,398** | **4,050** | 22,473 | 4,835 |

Hibrit yöntem bu havuzda %100 kapsama sağladı ve ortalama hatayı LR Delta’ya göre %7,26 azalttı. LSTM tek başına bu havuzun %77,88’inde kullanılabildi. Kapsama paydası, önceden seçilmiş 6.514 ortak test örneğidir.

![Tam kapsamalı yedi yöntemin ortalama ve P95 test hataları](docs/figures/01_B.png)

[Eksen bazında MAE, RMSE, R² ve tüm test ölçütleri](docs/results/test_metrics.csv) · [Kapsama](docs/results/test_coverage.csv) · [Doğrulama sonuçları](docs/results/validation_metrics.csv)

## Hata analizi

10 px/s altındaki hareketler Test B’de 5.110 kareyi oluşturdu. Hibritin LR karşısındaki iyileşmesi bu grupta geçerli geçmişe sahip 3.900 kareden geldi. Hız arttıkça konum hatası büyüdü.

![Test B hız grupları, örnek ve iz sayıları ile ortalama hatalar](docs/figures/02_B.png)

50 px/s ve üzerindeki 154 kare 16 izden geldi. Tek bir iz 96 kareyi oluşturdu. Bu grupta LR ve hibrit 4,835 px ortalamayı paylaştı. RF Delta 4,838 px ortalama ve daha düşük P95 verdi. Bu kadar az izde sıralama belirsizdir.

Aynı takip dizisindeki karelerin bağımlılığını dikkate almak için izler 1.000 kez eşleştirilmiş bootstrap ile örneklendi. B’de hibrit eksi LR ortalama farkı −0,134 px ve %95 aralığı [−0,168, −0,081] px oldu. A’da hibrit eksi LSTM aralığı [−0,052, +0,040] px ile sıfırı içerdi. [Tüm karşılaştırmalar](docs/results/test_bootstrap.csv)

## Proje klasör yapısı

```text
predictive-face-tracking-camera-robot/
├── collector/            RTP, YuNet, optik akış, Kalman ve kayıt
├── collect_data.py       Tek oturum ve çevrimdışı oynatma
├── natural_run.py        Linux üzerinde bölümlü kayıt
├── sync_natural.py       Tamamlanan bölümleri bütünlük kontrolüyle alma
├── analysis/             Keşifsel analiz ve görselleştirme
├── preprocessing/        Zaman hizalama ve hedef üretimi
├── models/
│   ├── baseline/         Klasik yöntemler
│   ├── machine_learning/ LR ve RF kodu, seçilen modeller
│   ├── deep_learning/    LSTM kodu, ağırlıkları ve ölçekleyici
│   └── hybrid/           Hıza ve geçmişe göre seçim
├── evaluation/           Kronolojik ayrım, metrikler ve grafikler
├── tests/                Çevrimdışı veri toplama testleri
├── requirements/         Ortama göre bağımlılıklar
├── docs/                 Şemalar, akademik özet, tablolar ve grafikler
└── example.py            Sentetik girdilerle CPU çıkarımı
```

## Kurulum ve çalıştırma

### Windows · Analiz, eğitim ve çevrimdışı örnek

Depo kökünde PowerShell ile Python 3.11 kullanın. Aşağıdaki örnek fiziksel kamera ve özel veri gerektirmez.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements/windows.txt
.\.venv\Scripts\python.exe -B example.py
```

Örnek önce [model dosyalarının SHA-256 değerlerini](models/SHA256SUMS) kontrol eder. Ardından 4 px/s için LSTM, 10 px/s için LR ve geçmiş yokluğunda LR seçimlerini gösterir. RF tahminini de hesaplar. Yalnızca güvenilir kaynaktan edinilmiş joblib dosyalarını yükleyin.

Özgün eğitim ortamı Windows, Python 3.11.9, PyTorch 2.11.0+cu128 ve CUDA 12.8 destekli RTX 3080 kullandı. CPU örneği için CUDA gerekmez. Özgün nihai değerlendirme kodu CUDA kullanır. Bazı EDA çizimleri Windows GDI+ gerektirir.

### Raspberry Pi · Veri toplama yazılımı

Bu komutlar Linux üzerinde ayrı bir Python 3.11 ortamı içindir. Yardım komutu canlı dinleme başlatmaz.

```bash
python3.11 -m venv .venv-pi
.venv-pi/bin/python -m pip install -r requirements/raspberry-pi.txt
.venv-pi/bin/python -B collect_data.py --help
```

OpenCV kurulumu FaceDetectorYN ve Lucas–Kanade desteği içermelidir. Pi bağımlılıkları uyumluluk aralığıdır. Gerçek model testleri için YuNet 2023mar ONNX dosyasını ayrıca edinip `models/face_detection_yunet_2023mar.onnx` yoluna yerleştirin. Üçüncü taraf dedektör ağırlığı depoya dahil edilmedi.

```bash
.venv-pi/bin/python -B -m unittest discover -s tests -v
.venv-pi/bin/python -B collect_data.py --offline datasets/offline --output datasets/replay --no-jpeg
```

İkinci komut için yerel olarak oluşturduğunuz `datasets/offline/` klasöründe kullanma izniniz olan JPEG dosyaları bulunmalıdır. Oynatma sırasında dosya okuma zamanı kullanılır. Bu kip özgün kare zamanlarını yeniden oluşturmaz.

### Yeniden üretilebilirlik kapsamı

Paylaşılan modeller ve örnek doğrudan çevrimdışı çıkarım içindir. Ham veriye dayalı tam eğitim ve nihai test akışı özel oturumları, kimlik listelerini ve özgün deney dosyalarını gerektirir. Yayın kopyasında ağ adresleri yerel örneklerle, kayıt kimliği `run_example` ile değiştirildi. Özgün kayıt boyutlarına yönelik doğruluk kontrolleri korundu. [Veri hazırlama sırası ve bağımlılıklar](docs/VERI.md) bu ayrımı açıklar.

## Sınırlamalar

- YuNet tabanlı interpolasyon hedefleri bağımsız gerçek konum etiketleri değildir. Algılayıcı gürültüsü hata ölçümüne yansır.
- Test aynı bir saatlik deneyin kronolojik son bölümüdür. Yeni bir kişi veya bağımsız bir deney üzerinde genelleme ölçülmedi.
- Yüksek hızlı hareketler seyrektir. Yüz kaybı bulunan ham karelerde başarı, ortak örneklerdeki kapsama oranından çıkarılamaz.
- Windows çıkarım süreleri Raspberry Pi performansını göstermez. Fiziksel servo takibi doğrulanmadı.

## Gelecekteki geliştirmeler

Farklı katılımcılar ve aydınlatma koşullarıyla bağımsız deneyler, elle doğrulanmış hedefler ve dengeli yüksek hız senaryoları önceliklidir. Sonraki mühendislik çalışmaları Pi üzerinde çıkarım maliyetini, gerçek sensör gecikmesini ve fiziksel takip hatasını ayrı ayrı ölçebilir.
