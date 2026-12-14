# Akademik rapor için deney özeti

**Makine Öğrenmesi ve Derin Öğrenme ile İki Eksenli Kamera Robotunda Öngörülü Yüz Takibi**

*Predictive Face Tracking for a Two-Axis Camera Robot Using Machine Learning and Deep Learning*

## Araştırma ve veri

Kendi fiziksel kamera robotumuzda sabit kamerayla kaydedilen doğal masa başı hareketlerinde yüz merkezinin 100 ms sonraki koordinatları tahmin edildi. XIAO ESP32-S3 Sense görüntüyü RTP/JPEG olarak iletti. Raspberry Pi tekil YuNet ölçümünü, Lucas–Kanade hareketini ve Kalman çıktısını aynı karede kaydetti. Eğitim ve çevrimdışı değerlendirme Windows üzerinde yapıldı. Servo gücü izole edildi.

| Gösterge | Sonuç |
|---|---|
| Kayıt | Tek katılımcı, 1 saat, 12 bölüm, 90.000 kare, 640 × 480 |
| Kareler arası süre | 40,000 ± 3,257 ms, maksimum 94,263 ms |
| Tek yüz / yüz yok / çoklu yüz | 53.009 / 36.984 / 7 |
| Geçerli 100 ms hedefleri | 49.738 |
| Mevcut tekil yüzü ve hedefi olan kareler | 46.103 |
| Eksiksiz dokuz girdi ve hedef | 45.959 |
| Ortak eğitim / doğrulama / test | 36.052 / 3.159 / 6.514 |
| Beş karelik geçerli geçmişle | 31.887 / 2.278 / 5.073 |

**Hedef oluşturma.** Monotonik tamsayı zamanında t + 100 ms hesaplandı. En çok 80 ms aralıklı iki geçerli tekil YuNet ölçümü arasında doğrusal interpolasyon uygulandı. Ekstrapolasyon, iz değişimi ve kayıp üzerinden geçiş engellendi. [Veri yöntemi ve şema](VERI.md)

**Deney düzeni.** Tek kayıt zamana göre %70, %15, %15 ayrıldı. Sınırların her iki yanında 1 s tampon kullanıldı. Geçmiş ve hedef dayanakları küme dışına çıkmadı. Öğrenilen ölçekler eğitim verisinden geldi. Model ve eşik seçimleri doğrulamada tamamlandı. Sabit protokol sonrasında açılan test ile yeniden ayarlama yapılmadı.

## Model yapılandırmaları

Dokuz girdinin sırası zaman farkı, yüz merkezi X/Y, kutu genişliği/yüksekliği, YuNet güveni, optik akış X/Y hızı ve nokta sayısıdır. Öğrenilen nihai modellerde çıktı Δx, Δy değerleridir. Sonuç mevcut merkeze eklenir.

| Yöntem | Yapılandırma |
|---|---|
| Sabit konum | Mevcut YuNet merkezi |
| CV Optical Flow | Merkez + 0,1 × güncel optik akış hızı |
| CV YuNet | Aynı izde 640 ms geçmişteki ölçümden hız |
| Kalman | x, y, vx, vy sabit hız modeli, gerçek zaman farkı, 100 ms ileri tahmin |
| LR Delta | StandardScaler ve iki çıktılı doğrusal regresyon |
| RF Delta | 100 ağaç, derinlik 16, yaprakta en az 10 örnek, tohum 42 |
| LSTM | 5 × 9 giriş, 32 gizli birimli tek katman, 16 ReLU, 2 doğrusal çıktı, 6.066 parametre |
| Hibrit | Geçerli geçmiş ve hız <10 px/s ise LSTM, aksi halde geçerli girdilerle LR, geçersiz girdide boş çıktı |

LSTM için Adam, 0,001 öğrenme oranı, MSELoss, 128 örneklik yığın, en çok 40 dönem, sabır 5 ve tohum 42 kullanıldı. En iyi dönem 21, gerçekleşen dönem sayısı 26 oldu. 5, 10 ve 15 karelik modellerin 1.412 ortak doğrulama örneğindeki ortalamaları sırasıyla 1,563, 1,626 ve 1,638 px oldu.

| Hibrit eşiği (px/s) | Doğrulama ort. (px) | P95 (px) |
|---:|---:|---:|
| 5 | 1,8698 | 4,615 |
| **10** | **1,8510** | 4,615 |
| 25 | 1,8545 | 4,610 |
| 50 | 1,8531 | 4,550 |

Seçim 3.159 doğrulama örneğindeki ortalamaya dayanır. [Eşik tablosu](results/thresholds.csv) · [LSTM adayları](results/lstm_candidates.csv)

## Nihai bulgular

**A grubunda** 5.073 kare ve 65 iz üzerinde LSTM 1,678 px ortalama ve 3,955 px P95 ile ilk sırada yer aldı. Hibrit 1,685 px ortalama ve 4,063 px P95 verdi. Hibritin LSTM’ye üstünlüğü gösterilemedi.

**B grubunda** 6.514 kare ve 83 iz üzerinde hibrit 1,718 px ortalama, 1,398 px medyan, 4,050 px P95 ve 22,473 px maksimum hata verdi. Aynı grupta LR 1,852 px, RF 1,864 px ve CV Optical Flow 1,892 px ortalama hata verdi. Hibritin ortalama hata azalması LR karşısında %7,26 ve CV Optical Flow karşısında %9,22 oldu. A ile B farklı örnek kümeleridir.

| Test B hibrit | X | Y |
|---|---:|---:|
| MAE (px) | 1,031 | 1,141 |
| RMSE (px) | 1,489 | 1,633 |
| R² | 0,9872 | 0,9474 |

**Hareket ve kapsama.** Test B’de 3.900 kez LSTM, 1.173 kez hız nedeniyle ve 1.441 kez eksik geçmiş nedeniyle LR seçildi. LSTM kullanılabilirliği %77,88, hibrit kapsaması %100’dür. Bu oranlar ortak test havuzuna aittir. 50 px/s ve üzerinde 154 kare ve 16 izde hibrit ve LR ortalama 4,835 px ile eşittir. RF ortalaması 4,838 px ve P95’i 11,520 px oldu. Hibrit P95’i bu grupta 12,936 px’tir. Hızlı karelerin 96’sı bir izden geldi.

**Belirsizlik.** Takip kimlikleri eşleştirilerek yerine koymalı 1.000 bootstrap örneklemesi yapıldı. Kare sayısıyla ağırlıklandırılmış ortalama hata farkının %95 aralığı A’da hibrit eksi LSTM için [−0,052, +0,040] px, B’de hibrit eksi LR için [−0,168, −0,081] px oldu. Aralıklar bu kayıttaki iz dağılımına koşulludur.

**Hesaplama maliyeti.** Windows CPU üzerinde hibrit tek örnek ortalaması 0,294 ms, P95 0,480 ms oldu. CUDA LSTM ve CPU LR birlikte 0,391 ms ortalama verdi. Önceki CPU ortalamaları LSTM 0,158 ms, LR 0,205 ms ve RF 5,603 ms idi. Önceki ölçümlerde 128, hibritte 3.159 çağrı kullanıldı. Hazır girdilerle ölçülen bu süreler kayıt ve görüntü işleme maliyetini içermez.

## Rapor için şekiller ve tablolar

| Şekil konusu | Dosya yolu |
|---|---|
| Ortalama ve P95, sekiz yöntem | [figures/01_A.png](figures/01_A.png) |
| Ortalama ve P95, tam kapsama | [figures/01_B.png](figures/01_B.png) |
| Hıza göre ortalama hata, kare ve iz sayısı | [figures/02_A.png](figures/02_A.png) · [figures/02_B.png](figures/02_B.png) |
| Doğrulama ve test için ayrı paneller | [figures/03_A.png](figures/03_A.png) · [figures/03_B.png](figures/03_B.png) |
| Birikimli hata dağılımı | [figures/04_A.png](figures/04_A.png) · [figures/04_B.png](figures/04_B.png) |
| Tahmin kapsaması | [figures/05_coverage.png](figures/05_coverage.png) |
| Hıza göre hibrit kararları | [figures/06_routes.png](figures/06_routes.png) |

[Test metrikleri](results/test_metrics.csv) · [Bootstrap](results/test_bootstrap.csv) · [Kapsama](results/test_coverage.csv) · [Model seçimi](results/test_routing.csv) · [Windows süreleri](results/latency.csv)

## Yorum sınırı

YuNet interpolasyonu bağımsız gerçek konum etiketi sağlamaz. Kronolojik test aynı bir saatlik deneyden gelir. Başka katılımcılara ve ortamlara genelleme doğrulanmadı. Raspberry Pi üzerinde eğitilmiş tahmin modeli entegrasyonu, gerçek zamanlı kontrol ve fiziksel servo takibi yapılmadı. Bu çalışma kısa vadeli piksel konumu tahminini değerlendirir.
