"""Turkish submission texts, filled from the saved results.

Writes:
* submission/proje_aciklamasi.md   - text to paste into the portal (long + short)
* submission/demo_konusma_metni.md - live demo script, 60-second click sequence, jury Q&A
"""
from __future__ import annotations

from . import config
from .textfmt import iyelik, iyelik_de

PILOT_TR = (
    "Türkiye'de gönüllü hanelerle dört haftalık bir pilot öneriyoruz (henüz yapılmadı). İlk iki hafta yalnızca "
    "ölçüm yapılır: hane çamaşır makinesini hangi gün ve kaçta çalıştırdığını kaydeder, saatlik toplam tüketim akıllı "
    "sayaçtan ya da panoya takılan bir ölçerden alınır. Sonraki iki hafta her gece 00.00'da ertesi gün için tavsiye üretilir; yoğun saat penceresi "
    "dağıtım şirketinin gün öncesi sinyalinden gelir ve hane her öneriyi reddedebilir. Ölçeceklerimiz: kaç öneri "
    "yapıldığı, kaçının kabul edildiği, kaçında hanenin kendi saatinde kaldığı, yoğun saatlerden kayan cihaz enerjisi "
    "(kWh) ve ölçülen günlük ev tepesi (kW). Pilot sonuçları bu başvurudaki simülasyondan ayrı raporlanır; birkaç hanede "
    "dört hafta nedensel bir tasarruf kanıtı değildir, ama önerilerin kullanılıp kullanılmadığını ve ölçümün nasıl "
    "yapılacağını gösterir."
)


def _has_external(N) -> bool:
    return "ext_days" in N


def portal_text(N) -> str:
    return f"""# Proje açıklaması (portala yapıştırmak için)

**Proje adı:** GridPredict – Akşam puantını evler arasında akıllıca dağıtan gece tavsiyesi

---

## Uzun sürüm

**Sorun.** Türkiye'de akşam puantı (17.00–22.00) gerçek bir yük: EPİAŞ'ın son {N['tr_n']} ayında puant, her ay 22.00–24.00'ten ortalama {N['tr_puant_gap']} GW daha yüklüydü. Çok zamanlı tarife bu yüzden herkese aynı şeyi söylüyor: 22.00'yi bekle (puant {N['tl_puant']}, gece {N['tl_gece']} TL/kWh). Ama herkes aynı anda başlatırsa yük gece yarısına taşınır ve yeni bir tepe oluşur. Üstelik yoğun saat sabit değil: günün en yüksek saati {N['tr_n']} ayın {iyelik_de(N['tr_peak_day'])} gündüz oluştu.

**Çözüm.** GridPredict her gece 00.00'da evin yarınki 24 saatini, son 7 günün aynı saatlerinden tahmin eder (model eğitimi gerekmez, ev başına günde ~3 ms). Dağıtım şirketinin yoğun saatlerine bakar ve haneye tek cümle söyler: "Çamaşır makinenizi 22.00'de başlatın" ya da "Bugün her zamanki saatiniz uygun". Cihazı puant dışına yalnızca tahmine göre evin kendi tepesini artırmıyorsa taşır; değmiyorsa rutine dokunmaz. Hane her zaman son kararı verir. Dağıtım şirketi hangi evlerin kaydırabileceğini ve toplam etkiyi görür.

**Kanıt.**
- **Londra, {N['lcl_homes']} gerçek ev:** Akıllı sayaç verisini 100 evlik {N['lcl_feeders']} gruba ayırdık ({N['lcl_feeder_days']} grup-günü; protokol çalıştırılmadan önce yazıldı, kural hiç ayarlanmadı). Sabit 22.00 zamanlayıcısında grubun günlük tepesi ortalama {N['lcl_peak_timer']} kW; GridPredict ile {N['lcl_peak_flexibility']} kW (%{N['lcl_pct_timer']} daha düşük, grup-günlerinin hepsinde). Dürüst not: saatleri tamamen rastgele dağıtmak tepeyi {N['lcl_gap_random_all']} kW daha düşük tutuyor, ama puanttan {N['lcl_shift_ratio']} kat daha az enerji kaydırıyor. İkisini birleştiren koordineli dağıtım pilotun sonraki adımı.
- **Almanya, 6 ev:** Aynı tahmin ve kural, hiç ayarlanmadan {N['ext_days']} hane-gününde denendi; tahmin 6 evin hepsinde dünün aynı saatinden daha isabetliydi.
- **Fransa, bir hane (2006–2010):** Tahmin, dünün aynı saatine göre %{N['mae_reduction_pct']} daha az hata yaptı. Gündüz senaryosunda saati değiştirmek {N['test_days']} günün yalnızca {iyelik_de(N['opp_days'])} değerdi: ürünün seçici olması bu yüzden.

**Enerjisa için değer (örnek hesap).** 1.000 evde, herkes öneriyi kabul ederse ve makine haftada ~4 gün çalışırsa: sabit zamanlayıcıya göre yaklaşık {N['lcl_per1000_kw']} kW daha düşük günlük tepe (10 adet 100 evlik grup) ve günde ~{N['lcl_per1000_kwh']} kWh puanttan geceye kayan yük. Çok zamanlı tarifedeki haneler için puanttan geceye kayan her kWh {N['tl_diff']} TL daha ucuz (EPDK, 4 Nisan 2026, vergiler hariç). Günde 8 kWh'e kadar tüketen hanede tek zamanlı fiyat ({N['tl_single_low']} TL) gece fiyatından bile düşük; bu yüzden asıl değer dağıtım şirketi tarafında.

**Demo.** Çevrim içi: https://gridpredict.streamlit.app · kurulum gerektirmeyen çevrimdışı HTML demo ve Türkçe Streamlit uygulaması: bir gün seçin, "Siz olsanız?" deyip saati kendiniz belirleyin, sonra gerçek ölçümleri gösterin. "Kendi verinle dene" sekmesi saatlik sayaç dosyasıyla yalnızca bilgisayarda yarının tavsiyesini üretir. 2 dakika 3 saniyelik seslendirilmiş tanıtım filmi ayrıca var.

**Sınırlar.** Tüm sonuçlar kaydedilmiş gerçek ölçümler üzerinde simülasyondur; makine her planda aynı enerjiyi tüketir, enerji tasarrufu yoktur. TL rakamları örnek hesaptır; hiçbir fatura gözlenmedi. Karbon etkisi hesaplanmadı (saatlik üretim karışımı gerekir). Türkiye'de hane verisi ve kullanıcı geri bildirimi henüz yok; pilot bunun için.

**Sonraki adım.** {PILOT_TR}

---

## Kısa sürüm (karakter sınırı varsa)

Türkiye'de akşam puantı her ay 22.00–24.00'ten ortalama {N['tr_puant_gap']} GW daha yüklü; çok zamanlı tarife ise herkesi aynı saate, 22.00'ye itiyor ve yeni bir tepe yaratıyor. GridPredict her gece evin yarınını tahmin edip her haneye kendi saatini söyler; kaydırmak evin tepesini artırıyorsa rutine dokunmaz. Londra'daki {N['lcl_homes']} gerçek evde, 100 evlik grupların günlük tepesi sabit 22.00 zamanlayıcısına göre %{N['lcl_pct_timer']} daha düşük kaldı. Sonuçlar simülasyondur; ölçülmüş tasarruf değil. Sıradaki adım: Türkiye'de 20 hanelik, başarı ölçütleri önceden yazılmış bir pilot.
"""


def script_text(N) -> str:
    return f"""# Demo konuşma metni

Hazırlık: çevrimdışı demo `submission/GridPredict_Demo.html` tarayıcıda açık (ya da çevrim içi uygulama https://gridpredict.streamlit.app). Seslendirilmiş 2 dakika 3 saniyelik tanıtım filmi ayrıca teslim edilir (`GridPredict_Tanitim.mp4`, altyazı `GridPredict_Tanitim.tr.srt`).

## 90 saniyelik canlı anlatım (sunum slaytlarıyla)

**[0:00–0:15] Sorun (slayt 1–2)**
"Türkiye'de akşam 17.00 ile 22.00 arası, her ay gece saatlerinden ortalama {N['tr_puant_gap']} gigavat daha yüklü. Çok zamanlı tarife bu yüzden herkese aynı şeyi söylüyor: 22.00'yi bekle. Peki herkes aynı anda başlatırsa ne olur? Yeni bir tepe."

**[0:15–0:35] Çözüm (slayt 3)**
"GridPredict her gece evin yarınını tahmin ediyor ve her haneye kendi saatini söylüyor: 'Makinenizi 22.00'de başlatın' ya da 'Bugün her zamanki saatiniz uygun'. Kaydırmak evin kendi tepesini artırıyorsa öneri yok; son karar her zaman hanenin."

**[0:35–0:55] Demo (slayt 4)**
"Aynı ev, iki akşam. Birinci gün makine 22.00'ye gidiyor: puanttan iki kilovatsaat çıkıyor, evin tepesi değişmiyor. İkinci gün 22.00 evin tepesini yükseltecekti; uygulama rutine dokunmuyor."

**[0:55–1:15] Kanıt (slayt 5)**
"Londra'da {N['lcl_homes']} gerçek akıllı sayacı yüz evlik gruplara ayırdık. Sabit zamanlayıcıya göre grubun günlük tepesi yüzde {N['lcl_pct_timer']} daha düşük. Saatleri rastgele dağıtmak tepeyi biraz daha düşürüyor ama puanttan {N['lcl_shift_ratio']} kat daha az yük kaydırıyor."

**[1:15–1:30] Enerjisa ve pilot (slayt 6)**
"Bin evde yaklaşık {N['lcl_per1000_kw']} kilovat daha düşük tepe ve günde {N['lcl_per1000_kwh']} kilovatsaat puanttan kayan yük; hesaplama neredeyse bedava. İstediğimiz şey yirmi hanelik, dört haftalık bir pilot. Bunlar simülasyon; gerçek etkiyi pilotta ölçeceğiz. Teşekkürler."

---

## 60 saniyelik demo (tıklama sırası, çevrimdışı HTML)

| Süre | Tıklama | Söylenecek |
|---|---|---|
| 0:00–0:10 | Sayfa açık: "Siz olsanız makineyi ne zaman çalıştırırdınız?" | "Bu Fransa'da gerçek bir hane. Makine her akşam 18.00'de çalışıyor; puant 17.00–22.00." |
| 0:10–0:25 | Test günü: **14.04.2010** | "Gece yarısı tahmini: öneri 22.00. Puant dışı ve evin tahmini tepesi yükselmiyor." |
| 0:25–0:40 | "Sizin tercihiniz" → **18.00**, sonra **Gerçek ölçümleri göster** | "Siz rutininizde kaldınız. Gerçek ölçümleri gösteriyorum: 22.00'de evin tepesi değişmedi, iki kilovatsaat puanttan çıktı." |
| 0:40–0:55 | Test günü: **17.06.2010** | "Bugün öneri her zamanki saat: 22.00 tahmini tepeyi yükseltecekti. Uygulama seçici." |
| 0:55–1:00 | Aşağı kaydır: "Pilot ölçeğinde ne kayar?" | "Bin hanede, herkes kabul ederse, günde yaklaşık {N['lcl_per1000_kwh']} kilovatsaat puanttan çıkar (Londra testi)." |

Yedek: Streamlit uygulamasında **Akşam puantı (ana senaryo)** sekmesi, **Kendi verinle dene** → "Sentetik biçim örneğiyle dene".

---

## Jürinin sorabileceği sorular

**1. Random Forest gerçekten gerekli mi?**
Bu hanede, hayır. Random Forest dünün aynı saatine göre hatayı yaklaşık %{N['mae_reduction_pct']} azalttı ({N['mae_previous_day']} → {N['mae_random_forest']} kW). Sonradan eklediğimiz 7 günlük aynı saat medyanı pratikte aynı ({N['mae_same_hour_median_7d']} kW; fark aralığı {N['rf_vs_median_lo']} ile {N['rf_vs_median_hi']} kW) ve eğitim gerektirmiyor. Bu yüzden başka evlere ve pilota medyanla gidiyoruz; Almanya'daki altı evde de medyan dünün aynı saatinden daha isabetliydi.

**2. Gelecekteki verinin modele sızmasını nasıl engellediniz?**
Tahmini gece 00.00'da veriyoruz; her girdi en az 24 saat geride ve kaydırmalar satır sayısıyla değil saatle yapılıyor. Veriyi günlere göre kronolojik böldük, modeli testte hiç güncellemedik. Kanıt: test gününün ve sonrasının ölçümlerini rastgele değerlerle değiştirdik, hiçbir tahmin ya da tavsiye değişmedi; demonun gece yarısı ekranı ve indirilen CSV de değişmiyor. Gerçek veride {N['checks_passed']} kontrolün hepsi geçti.

**3. Bu elektrik ya da para tasarrufu sağlıyor mu?**
Enerji tasarrufu yok: makine her planda aynı 2 kWh'i tüketiyor, değişen yalnızca saati. Fatura için örnek hesap: EPDK'nın 4 Nisan 2026 tarifesinde çok zamanlı mesken için puant {N['tl_puant']}, gece {N['tl_gece']} TL/kWh (vergiler hariç); puanttan geceye kayan her kWh {N['tl_diff']} TL daha ucuz. Almanya simülasyonunda bu, hane-günü başına yaklaşık {N['tl_de_flex']} TL eder. Tek zamanlı tarifedeki hanede fark yok; günde 8 kWh'e kadar tek zamanlı fiyat ({N['tl_single_low']} TL) gece fiyatından bile düşük. Hiçbir faturayı gözlemedik. Asıl değer dağıtım şirketi tarafında: puant yükü ve evlerin toplam tepesi. Karbon etkisi puant ile gece saatleri arasındaki saatlik üretim karışımı farkına bağlı; bunu EPİAŞ'ın saatlik üretim verisiyle hesaplamak gerekiyor (veri giriş istediği için bu başvuruda yapılmadı); 20 hanelik bir pilot karbonu ölçemez.

**4. Neden basit bir zamanlayıcı yetmiyor?**
Sabit bir 22.00 zamanlayıcısı daha çok enerji kaydırır, ama herkes aynı zamanlayıcıyı kullanırsa yük 22.00'de toplanır ve yeni bir tepe oluşur. Londra'daki 100 evlik gruplarda günlük tepe zamanlayıcıyla ortalama {N['lcl_peak_timer']} kW, GridPredict ile {N['lcl_peak_flexibility']} kW. Saatleri rastgele dağıtmak tepeyi {N['lcl_peak_random_all']} kW'a indirir ama puanttan çok daha az yük kaydırır ({N['lcl_shift_random_all']} kWh'e karşı {N['lcl_shift_flexibility']} kWh). En iyisi muhtemelen ikisinin birleşimi: tahmine göre güvenli saatler arasında evleri dağıtmak; bunu pilotta deneyeceğiz.

**5. Sonuçlar Türkiye'deki evlere genellenebilir mi?**
Doğrudan değil: Fransa'da bir hane ve Almanya'da altı ev Türkiye'yi temsil etmiyor; EPİAŞ verisi de günün zirvesinin mevsime göre değiştiğini gösteriyor. Yöntem ise yalnızca saatlik ortalama güç istiyor ve her saatlik sayaç verisinde aynen çalışıyor ("Kendi verinle dene"). Pilot hanelerde bu veri akıllı sayaçtan ya da panoya takılan bir ölçerden alınır; hane onayıyla ve yalnızca saatlik tüketim.

### Yedek sorular

**6. Bu sonuçlar şans eseri olabilir mi?**
Güven aralıklarını günleri eşleştirerek yeniden örnekleyerek hesapladık; Random Forest ile dünün aynı saati arasındaki fark sıfırı kapsamıyor. 12 çeyreklik geriye dönük testte Random Forest {N['wf_folds']} çeyreğin {iyelik_de(N['wf_rf_wins_pd'])} daha isabetliydi. Dürüst not: ağaç derinliği daha sonraki bir dönemde seçildiği için bu test geriye dönük bir kontrol, gerçek zamanlı bir deneme değil.

**7. Mavi bant ne anlatıyor?**
Doğrulama döneminin hatalarından saat saat kurduğumuz, %{N['interval_target']} kapsamayı hedefleyen ampirik bir hata bandı. Test döneminde gerçek değerlerin %{iyelik(N['interval_cov'])} bandın içinde kaldı. Biçimsel bir garanti taşımıyor.

**8. Kişisel veri ne olacak?**
"Kendi verinle dene" dosyayı yalnızca tarayıcı oturumunun belleğinde işler; diske, raporlara ya da teslim paketine yazmaz. Pilotta isim, adres, sayaç numarası gibi bilgiler araştırma dosyasına yazılmayacak; hane KVKK kapsamında açık rıza verir ve her an çıkabilir; veri yalnızca saatlik tüketimdir.

**9. Kullanıcılar bu tür önerileri kabul eder mi?**
Bilmiyoruz; bu yüzden ölçmek istiyoruz. Yayımlanmış bir örnek: Ofgem'in 2017 raporunda Low Carbon London dinamik tarife deneyinin anketini dolduran 708 katılımcının %77'si, imkânı olsa tarifede kalmak istediğini söyledi. Bu bizim kabul oranımız değil; pilotun ilk ölçütü kabul oranı.


**10. Demoda 14.00 tarife açısından daha ucuz değil mi?**
Evet, ve bunu saklamıyoruz. Gündüz senaryosu yalnızca evin kendi günlük tepesine bakıyor: 16.00 çevrimi 16.00–18.00 arası çalışır ve bir saati puanta girer ({N['tl_cycle_16']} TL), 14.00 çevrimi tamamen gündüzdedir ({N['tl_cycle_14']} TL, çok zamanlı tarife, vergiler hariç). O gün 14.00 evin tepesini yükseltirdi ama faturayı düşürürdü. Bu yüzden şebeke ve fatura hedefini ayrı kurduk: esneklik kuralı puanta göre çalışır ve evin tepesini tahmine göre yükseltmeyen saatleri seçer. Üründe iki hedef birlikte gösterilir, hane seçer.

---

Yedek cevap: **"MAE ne demek?"** Tahminin her saatte ortalama kaç kilovat yanıldığı. {N['mae_random_forest']} kW, bu evin ortalama {N['mean_hour_kw']} kW'lık tüketimine göre hâlâ büyük bir hata; tek bir evin talebi çok oynak.
"""


def write_texts(N) -> None:
    config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    (config.SUBMISSION_DIR / "proje_aciklamasi.md").write_text(portal_text(N), encoding="utf-8")
    (config.SUBMISSION_DIR / "demo_konusma_metni.md").write_text(script_text(N), encoding="utf-8")
