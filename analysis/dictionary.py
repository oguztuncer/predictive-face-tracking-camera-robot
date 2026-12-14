"""İşlenmiş tablonun alan tanımları ve model rolleri."""
from preprocessing.targets import COLUMNS, EXTRA, EDA, FEATURES, table

FIELDS = """session_id|Kimlik|Kayıt bölümünün kimliği
frame_id|Kimlik|Deney boyunca artan kare numarası
timestamp_ns|Zaman|Son RTP paketinin alıcıda monotonik zamanı (ns)
rtp_timestamp|Zaman|Kaynak RTP saat sayacı, ns cinsinden değildir
elapsed_ms|Zaman|Bölümün ilk karesinden geçen süre (ms)
dt_ms|Zaman|Bölüm içindeki önceki kareye uzaklık (ms)
track_id|Gruplama|Kesintisiz takip kimliği, kişi kimliği değildir
image_width|Geometri|Orijinal görüntü genişliği (px)
image_height|Geometri|Orijinal görüntü yüksekliği (px)
image_path|Arşiv|Bölüm klasörüne göre JPEG yolu
image_saved|Arşiv|JPEG yazımı başarılı
face_detected|Maske|En az bir yüz algılandı
face_count|Maske|YuNet yüz sayısı
face_x|Girdi|Tekil yüz merkezinin yatay koordinatı (px)
face_y|Girdi|Tekil yüz merkezinin dikey koordinatı (px)
bbox_x|Geometri|Kutunun sol kenarı (px)
bbox_y|Geometri|Kutunun üst kenarı (px)
bbox_w|Girdi|Kutu genişliği (px)
bbox_h|Girdi|Kutu yüksekliği (px)
yunet_confidence|Girdi|Tekil YuNet skoru (0–1)
yunet_inference_ms|Performans|YuNet model çağrısı (ms)
detection_status|Maske|Algılama durumu
tracking_state|Maske|Takip durumu ve sürekliliği
tracking_source|Maske|Takip konumunun kaynağı
track_x|Karşılaştırma|Takip merkezi X (px), başlangıçta YuNet
track_y|Karşılaştırma|Takip merkezi Y (px), başlangıçta YuNet
flow_points|Girdi|Takip noktalarının sayısı
displacement_x|Alternatif girdi|Yatay LK hareketi (px)
displacement_y|Alternatif girdi|Dikey LK hareketi (px)
velocity_x|Girdi|Gerçek zaman farkıyla yatay LK hızı (px/s)
velocity_y|Girdi|Gerçek zaman farkıyla dikey LK hızı (px/s)
tracking_ms|Performans|Takip aşaması (ms)
kf_pred_x|Referans|Ölçüm öncesi Kalman konumu X (px)
kf_pred_y|Referans|Ölçüm öncesi Kalman konumu Y (px)
kf_x|Referans|Mevcut Kalman konumu X (px)
kf_y|Referans|Mevcut Kalman konumu Y (px)
kf_vx|Referans|Kalman yatay hızı (px/s)
kf_vy|Referans|Kalman dikey hızı (px/s)
kf_updated|Referans|YuNet ölçümüyle güncelleme yapıldı
kf_valid|Referans|Geçerli filtre durumu var
kf_future_x|Referans|Kalman gelecek tahmini X (px), etiket dışı
kf_future_y|Referans|Kalman gelecek tahmini Y (px), etiket dışı
kf_horizon_ms|Ayar|Kalman tahmin ufku (ms)
kalman_ms|Performans|Filtre işlem süresi (ms)
queue_wait_ms|Performans|FIFO girişinden çıkışına geçen süre (ms)
processing_ms|Performans|Algılama başlangıcından Kalman sonuna kadar (ms)
recording_ms|Performans|Kayıt girişinden CSV satır hazırlığına kadar (ms), CSV yazımı hariç
recording_run_id|Gruplama|Ortak deney kimliği, bölme ve gruplama anahtarı
run_dt_ms|Girdi|Bölümler dahil önceki kareyle monotonik zaman farkı (ms)
target_time_ns|Denetim|t + 100 milyon ns
target_x|Hedef|100 ms sonraki YuNet merkezi X (px)
target_y|Hedef|100 ms sonraki YuNet merkezi Y (px)
target_status|Denetim|Hedef üretim sonucu veya ilk ret nedeni
left_frame_id|Denetim|Gelecekteki sol YuNet dayanağı
right_frame_id|Denetim|Gelecekteki sağ YuNet dayanağı
bracket_ms|Denetim|İki dayanak aralığı (ms)
alpha|Denetim|Sağ dayanağın ağırlığı (0–1)"""


def dictionary(info, rows):
    types = dict(info["types"], recording_run_id="string",target_status="string",
                 left_frame_id="int64", right_frame_id="int64",target_time_ns="int64")
    entries = [s.split("|") for s in FIELDS.splitlines()]
    assert [k for k,*_ in entries]==COLUMNS+EXTRA
    assert {k for k,role,_ in entries if role=="Girdi"}==set(FEATURES)
    table(EDA/"data_dictionary.csv",["alan","kaynak","tip","rol","eksik","tanım"],
          ((k,"ham" if k in COLUMNS else "ek",types.get(k,"float64"),role,
            sum(getattr(r,k) is None for r in rows),detail) for k,role,detail in entries))
