# Veri toplama ve CSV şeması

[README](../README.md) · [Veri sözlüğü](data_dictionary.csv) · [Ham başlık](measurements_schema.csv) · [İşlenmiş başlık](processed_schema.csv)

## Kayıt birimi

Kendi iki eksenli kamera robotumuzun sabit kamerasından alınan 640 × 480 JPEG kareler tek bir doğal hareket deneyini oluşturur. Beş dakikalık bölüm sınırı kayıt dosyalarını ayırır. Bir takip dizisi sürekliliği doğrulanırsa fiziksel olarak bir sonraki bölüme uzanabilir.

Her oturum yerel olarak algoritma ayarlarını içeren `metadata.json`, kare başına bir satır içeren `measurements.csv`, kapanış sayaçlarını içeren `summary.json` ve özgün baytların tutulduğu `frames/` klasöründen oluşur. Kareler üzerinden çizim yapılmaz. Özel dosyaların hiçbiri bu depoda yer almaz.

Kayıt satırı asenkron bir arayüzden üretilmez. Alıcı, algılayıcı, takipçi ve filtre aynı kare numarası ve monotonik zamanı taşımalıdır. Yanlış eşleşme hata olarak ele alınır.

## Şema

Her iki örnek CSV yalnızca başlık satırı içerir. UTF-8, virgül ayırıcı, ondalık nokta ve boş hücre kullanılır. Boole alanlarının kodları 0 ve 1’dir. Geçersiz koordinat ya da hız boş bırakılır. Sıfır geçerli bir ölçüm olabilir. Veri sözlüğünün `eksik` sütunu 90.000 satırlık deneydeki boş hücre sayısını verir.

| Ham sütunlar | Adet | İçerik |
|---|---:|---|
| 1–7 | 7 | Oturum, kare, zaman, iz anahtarları |
| 8–11 | 4 | Görüntü boyutu, yerel göreli yol, kayıt durumu |
| 12–22 | 11 | YuNet merkezi, kutu, güven, süre ve algılama durumu |
| 23–32 | 10 | İz durumu, kaynak, konum, nokta, hareket, hız ve süre |
| 33–44 | 12 | Kalman önceki tahmini, filtrelenmiş durum, geçerlilik, ileri tahmin ve süre |
| 45–47 | 3 | FIFO beklemesi, işlem ve kayıt süreleri |

- `timestamp_ns` alıcının monotonik saatinden gelen 64 bit tamsayıdır. Cihazlar arası duvar saati değildir. `rtp_timestamp` kaynağın ayrı saat alanındadır.
- `dt_ms` bölümün ilk karesinde boştur. `run_dt_ms` tüm kayıt zamanına göre yeniden hesaplanır.
- Koordinat başlangıcı görüntünün sol üst köşesidir. X sağa, Y aşağı büyür. Kutu başlangıcı sol üst köşedir. Merkez, her eksende başlangıca ilgili boyutun yarısı eklenerek hesaplanır.
- `track_id` kesintisiz iz numarasıdır. Kişi tanımlamaz. Tekil yüz ölçümü yokken YuNet merkezi boş kalır. Geçerli kısa bir takip tahmini yine bulunabilir.
- `queue_wait_ms` FIFO giriş ve çıkışı arasındadır. `processing_ms` algılamanın başlangıcından Kalman sonuna kadar geçen süredir. `recording_ms` kaydediciye girişten CSV satırı hazırlığına kadardır. CSV yazımının tamamını kapsamaz.

## 100 ms hedefleri

İşlenmiş tabloda ilk 47 sütun korunur. Eklenen alanların grupları aşağıdadır.

| Alan | Kullanım |
|---|---|
| `recording_run_id` | Bölümleri aynı deneyde gruplar. |
| `run_dt_ms` | Önceki kareye gerçek zaman farkı, model girdisi. |
| `target_time_ns` | Mevcut zaman + 100.000.000 ns. |
| `target_x`, `target_y` | Gelecekteki tekil yüz merkezi için interpolasyon hedefi. |
| `target_status` | Geçerlilik veya ret nedeni. |
| `left_frame_id`, `right_frame_id`, `bracket_ms`, `alpha` | Dayanaklar, aralık ve sağ dayanağın ağırlığı. |

Hedef zamanı τ için sol ve sağ ölçümler L ve R olsun. Zamanlar tL ≤ τ ≤ tR koşulunu sağlar. Tam isabette ölçüm doğrudan alınır. Aksi halde α = (τ − tL) / (tR − tL) ve hedef = (1 − α) L + α R kullanılır. İki dayanağın aralığı en çok 80 ms’dir. Dayanakların ikisi de mevcut kareden sonra olmalıdır. Aynı iz ve veri bölümü korunur. LOST, AMBIGUOUS ve 150 ms üzerindeki adımlar sürekliliği bozar.

Örneğin 80 ve 120 ms sonraki ölçümler (310, 235) ve (314, 237) olsaydı 100 ms hedefi (312, 236) olurdu. Bu sayılar yapaydır.

Hedef ve dayanak sütunları girdi olarak kullanılmaz. `kf_future_x` ve `kf_future_y` yalnızca referans tahminleridir. İşlenmiş hedefler bağımsız elle işaretlenmiş konumlar değildir.

## Özgün akışın kaynak haritası

| Sıra | Dosyalar | Gereken yerel veri |
|---|---|---|
| 1 | `collect_data.py`, `natural_run.py`, `sync_natural.py` | Yerel dedektör, bağımsız akış ve cihaz yapılandırması |
| 2 | `preprocessing/targets.py`, `analysis/eda.py` | Oturumlar, çalışma bildirimi, doğrulama özetleri |
| 3 | `evaluation/baselines.py`, `evaluation/chronology.py` | Tam işlenmiş ölçümler, hedef dayanakları ve süreklilik bilgisi |
| 4 | `models/machine_learning/train.py`, `models/deep_learning/train.py` | Kronolojik eğitim ve doğrulama kimlikleri ile ölçümler |
| 5 | `evaluation/final_evaluation.py`, `evaluation/final_scores.py` | Özgün deney dosyaları, önceki aşama çıktıları ve sabitlenen model paketleri |

Özgün akıştaki 90.000 satır, 12 bölüm ve örnek sayısı kontrolleri bu deney içindir. Yeni verilerde bu varsayımlar ve kayıt yolları yeniden değerlendirilmelidir. `docs/results/` yayımlanan toplulaştırılmış tablolardır. Çalışma betiklerinin özel `results/` ve `datasets/` dizinlerinin yerini tutmaz.

## Dağıtım kopyası

- Özgün özel ağ adreslerinin yerine yerel döngü adresi ve gerçek bir sunucuya çözülmeyen örnek alan adı kondu. Model ve test görüntüsü yolları depo köküne göre göreli hale getirildi. Gerçek aktarım ayrı yerel yapılandırma gerektirir.
- Deney kimliği örnek metinle değiştirildi. İki pilot oturumun özel kimlikleri ve bu oturumlara bağlı ek EDA karşılaştırması çıkarıldı.
- LR ve RF dosyalarında tahminci, ayarlar ve gerekli girdi bilgileri korundu. Özel deney üstverileri çıkarıldığı için paketlerin SHA-256 değerleri özgün deneydekilerden farklıdır. LSTM ağırlıkları aynıdır. LSTM yapılandırmasından cihaz ve deney tanımları çıkarıldı.
- Depo kapsamı dosya izin listesiyle sınırlandırıldı. Yeni bir belge veya kaynak eklenirken gizlilik incelemesinden sonra `.gitignore` listesine ayrıca eklenmelidir. Yeni kayıtlar depoya eklenmemelidir.
