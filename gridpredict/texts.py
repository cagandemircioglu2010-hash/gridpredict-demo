"""Turkish submission texts, filled from the saved results.

Writes:
* submission/proje_aciklamasi.md   - text to paste into the portal (long + short)
* submission/demo_konusma_metni.md - live demo script, 60-second click sequence, jury Q&A
"""
from __future__ import annotations

from . import config
from .textfmt import iyelik, iyelik_de

PILOT_TR = (
    "Türkiye'de 20 gönüllü haneyle dört haftalık bir pilot öneriyoruz (henüz yapılmadı). İlk iki hafta yalnızca "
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

**Sorun.** Türkiye'de akşam puantı (17.00–22.00) gerçek bir yük: EPİAŞ'ın son {N['tr_n']} ayının her birinden seçtiğimiz bir hafta içi günde puant, 22.00–24.00'ten daha yüklüydü (ortalama {N['tr_puant_gap']} GW, {N['tr_n']} günün hepsinde). Çok zamanlı tarife bu yüzden herkese aynı şeyi söylüyor: 22.00'yi bekle (puant {N['tl_puant']}, gece {N['tl_gece']} TL/kWh). Ama herkes aynı saate geçerse yük gece yarısına taşınır: Londra'daki gerçek ev yüklerine cihaz eklenerek yapılan simülasyonda, evlerin her zamanki saatleri farklıyken herkesin 22.00'ye geçmesi 100 evlik grubun akşam tepesini bugünkünden %{N['sv_varied_usual_pct_timer']} yükseltti. Bu risk, zamanlayıcılı cihazlar ve elektrikli araçlar yaygınlaştıkça büyür. Üstelik yoğun saat sabit değil: günün en yüksek saati {N['tr_n']} ayın {iyelik_de(N['tr_peak_day'])} gündüz oluştu.

**Çözüm.** GridPredict her gece 00.00'da evin yarınki 24 saatini, son 7 günün aynı saatlerinden tahmin eder (model eğitimi gerekmez; ev başına gecede ~{N['ms_per_home']} ms, bu dizüstünde ölçüldü). Dağıtım şirketinin yoğun saatlerine bakar ve haneye tek cümle söyler: "Çamaşır makinenizi 22.00'de başlatın" ya da "Bugün her zamanki saatiniz uygun". Bir eve yalnızca, tahmine göre evin en yüksek saatlik tüketimini artırmayan saatler önerilir; değmiyorsa rutine dokunulmaz. Dağıtım şirketi tarafında evler bu güvenli saatlere dağıtılır, böylece herkes aynı saate yığılmaz; hanenin yarın çalıştırıp çalıştırmayacağını bildirmesi gerekmez. Sinyal dağıtım şirketinden, bildirim perakende şirketinin uygulamasından ya da SMS'le gelir; hane her öneriyi reddedebilir.

**Kanıt.**
- **Londra, daha önce kullanılmamış 1.000 gerçek ev, önceden yazılmış test:** 100 evlik grupların günlük tepesi koordineli öneriyle {N['co_peak_coordinated']} kW; saatleri rastgele dağıtmakla {N['co_peak_random_all']} kW, herkes 22.00'de {N['co_peak_timer']} kW. Önceden yazılan başarı ölçütü geçti: rastgele dağıtımdan {N['co_gap_random_all']} kW daha düşük tepe (%95 güven aralığı {N['co_gap_random_all_lo']}–{N['co_gap_random_all_hi']}) ve puanttan %{N['co_shift_vs_random_pct']} daha çok kaydırma. Tahminin katkısı (sonradan eklendi): tahmin kullanmadan evleri 18–22'ye eşit dağıtmak {N['sv_base_peak_even_stagger']} kW veriyor; koordineli öneri bundan {N['sv_base_gap_even']} kW daha düşük ve %{N['sv_base_shift_vs_even_pct']} daha çok kaydırıyor.
- **Duyarlılık (sonradan eklendi, kurallar değişmedi):** Evlerin saatleri farklıyken ve herkes katıldığında koordineli öneri grubun tepesini bugüne göre %{N['sv_varied_usual_pct_coordinated']} düşürdü. Hanenin niyetini bilmeden de sonuç aynı ({N['sv_no_intent_peak_coordinated']} kW). Zayıf yan: katılım düşükken (%30; herkes 18.00'deyse %50) katılanları 22.00'ye almak eşit ya da daha iyi; koordinasyonun değeri katılımla büyüyor.
- **Nasıl buraya geldik:** İlk 1.000 Londra evinde esneklik kuralı tek başına sabit zamanlayıcıdan {N['lcl_gap_timer']} kW düşük tepe verdi, ama rastgele dağıtım biraz daha iyiydi; koordineli öneriyi bu yüzden tasarladık.
- **Almanya ve Fransa:** Aynı tahmin, hiç ayarlanmadan Almanya'da 6 evin {N['ext_days']} hane-gününde denendi ve 6 evin hepsinde dünün aynı saatinden daha isabetliydi. Fransa'daki hanede (2006–2010) saatlik hata, dünün aynı saatine göre %{N['mae_reduction_pct']} daha azdı.

**Enerjisa için değer (simülasyon ve örnek hesap).** 1.000 evin toplam yükünün günlük tepesi, evlerin saatleri farklıyken (Londra'daki gerçek yüklerle): katılım %50 olursa bugünden ~{N['sv_varied_accept_50_drop1000_coordinated']} kW, %100 olursa ~{N['sv_varied_usual_drop1000_coordinated']} kW düşük (ev başına ~{N['sv_perhome_kw']} kW); herkes aynı 22.00 zamanlayıcısını kullansaydı ~{N['sv_rise1000_timer']} kW yüksek olurdu. %100 katılımda günde ~{N['sv_varied_usual_kwh1000_coordinated']} kWh puanttan kayar; hanelerin hepsi çok zamanlı tarifede olsaydı bu, hanelerin faturasında ~{N['sv_varied_usual_tl1000_coordinated']} TL/gün ederdi (müşterinin kazancı; Enerjisa için gelir değil) (EPDK, 4 Nisan 2026, vergiler hariç; puant − gece {N['tl_diff']} TL/kWh). Günde 8 kWh'e kadar tüketen hanede tek zamanlı fiyat ({N['tl_single_low']} TL) gece fiyatından bile düşük; bu yüzden asıl değer dağıtım şirketi tarafında: daha düşük akşam tepesi ve aynı senaryoda hat kaybı göstergesinde %{N['sv_varied_usual_loss_coordinated']} düşüş (herkes 18.00'deyken %{N['co_loss_coordinated']}).

**Demo.** Çevrim içi: https://gridpredict.streamlit.app. İlk sekme dağıtım şirketinin ekranı: 100 evlik grubun akşam yükü, katılım oranına ve evlerin saatlerine göre. İkinci sekme tek bir hanenin akşamı: gece yarısı tavsiyesi, sonra gerçek ölçümler. Kurulum gerektirmeyen çevrimdışı HTML demoda bir gün seçip "Siz olsanız?" deyin, saati kendiniz belirleyin, sonra gerçek ölçümleri açın. 2 dakika 33 saniyelik seslendirilmiş tanıtım filmi ayrıca var. "Kendi verinle dene" sekmesi saatlik sayaç dosyasıyla yarının tavsiyesini üretir.

**Sınırlar.** Tüm sonuçlar kaydedilmiş gerçek ölçümler üzerinde simülasyondur; makine her planda aynı enerjiyi tüketir, enerji tasarrufu yoktur. TL rakamları örnek hesaptır; hiçbir fatura gözlenmedi. Karbon: EPİAŞ'ın bir yıllık saatlik üretim verisiyle ({N['co2_hours']} saat, IPCC yaşam döngüsü katsayıları) puantın ortalama yoğunluğu {N['co2_puant']}, 22.00–24.00'ün {N['co2_gece']} g CO₂e/kWh; yani puanttan geceye kaydırmak iklim için pratikte nötr, hatta biraz olumsuz (kWh başına {N['co2_delta']} g; 1.000 evde günde {N['co2_kg_day']} kg). Gece doğal gazın payı azalıp kömür ve linyitin payı biraz arttığı için. GridPredict'in değeri karbon değil, şebeke tepesi ve hat kaybı. Sinyal değiştirilebilir, ama hangi saatin temiz olduğunu göstermek için lisanssız güneşi de içeren saatlik veri gerekir (bu tabloda yok). Türkiye'de hane verisi ve kullanıcı geri bildirimi henüz yok; pilot bunun için.

**Sonraki adım.** {PILOT_TR}

---

## Kısa sürüm (karakter sınırı varsa)

Türkiye'de akşam puantı, son {N['tr_n']} ayın her birinden seçilen günde 22.00–24.00'ten ortalama {N['tr_puant_gap']} GW daha yüklü; çok zamanlı tarife ise herkese "22.00'yi bekle" diyor. Herkes aynı saate geçerse yeni bir tepe oluşur: Londra'daki gerçek yüklerle yapılan simülasyonda, evlerin saatleri farklıyken bu tepe bugünkünden %{N['sv_varied_usual_pct_timer']} yüksek. GridPredict her gece evin yarınını tahmin eder ve evleri, kendi en yüksek saatlik tüketimlerini artırmayan farklı saatlere dağıtır. Daha önce kullanılmayan 1.000 Londra evinde, önceden yazılmış bir testte, 100 evlik grupların günlük tepesi rastgele saat dağıtımına göre {N['co_gap_random_all']} kW, herkesin 22.00'sine göre %{N['co_pct_timer']} daha düşük kaldı. Koordinasyonun değeri katılımla büyür; az katılımda basit kaydırma da işe yarar. Karbon etkisi pratikte nötr (EPİAŞ'ın bir yıllık saatlik üretim verisi): değer şebeke tepesinde. Sonuçlar simülasyondur. Sıradaki adım: Türkiye'de 20 hanelik, başarı ölçütleri önceden yazılmış bir pilot.
"""


def script_text(N) -> str:
    return f"""# Demo konuşma metni

Hazırlık: çevrimdışı demo `submission/GridPredict_Demo.html` tarayıcıda açık (ya da çevrim içi uygulama https://gridpredict.streamlit.app). Seslendirilmiş 2 dakika 33 saniyelik tanıtım filmi ayrıca teslim edilir (`GridPredict_Tanitim.mp4`, altyazı `GridPredict_Tanitim.tr.srt`).

## 90 saniyelik canlı anlatım (sunum slaytlarıyla)

**[0:00–0:15] Sorun (slayt 1–2)**
"Türkiye'de akşam 17.00 ile 22.00 arası, son on iki ayın her birinden seçtiğimiz günde, gece saatlerinden ortalama {N['tr_puant_gap']} gigavat daha yüklüydü. Çok zamanlı tarife bu yüzden herkese aynı şeyi söylüyor: 22.00'yi bekle. Peki herkes aynı anda başlatırsa? Londra'daki gerçek ev yükleriyle yaptığımız simülasyonda, evlerin saatleri bugün farklıyken, herkesin 22.00'si akşam tepesini yüzde {N['sv_varied_usual_pct_timer']} yükseltti."

**[0:15–0:35] Çözüm (slayt 3)**
"GridPredict her gece evin yarınını tahmin ediyor ve her haneye kendi saatini söylüyor: 'Makinenizi 22.00'de başlatın' ya da 'Bugün her zamanki saatiniz uygun'. Kaydırmak evin en yüksek saatlik tüketimini artırıyorsa öneri yok; evler farklı saatlere dağıtılıyor; son karar her zaman hanenin."

**[0:35–0:55] Demo (slayt 4)**
"Aynı ev, iki akşam. Birinci gün makine 22.00'ye gidiyor: puanttan iki kilovatsaat çıkıyor, evin tepesi değişmiyor. İkinci gün tahmine göre 22.00 evin en yüksek yükünü artıracaktı; uygulama rutine dokunmuyor."

**[0:55–1:15] Kanıt (slayt 5)**
"Londra'da daha önce kullanmadığımız bin gerçek evi yüz evlik gruplara ayırdık ve testi sonucu görmeden önce yazdık. Koordineli öneriyle grubun günlük tepesi, saatleri rastgele dağıtmaya göre {N['co_gap_random_all']} kilovat, herkesin 22.00'sine göre yüzde {N['co_pct_timer']} daha düşük; üstelik puanttan rastgeleye göre yüzde {N['co_shift_vs_random_pct']} daha çok yük kayıyor."

**[1:15–1:30] Enerjisa ve pilot (slayt 6)**
"Bin evde, evlerin yarısı katılırsa akşam tepesi bugünden yaklaşık {N['sv_varied_accept_50_drop1000_coordinated']} kilovat düşük; herkes katılırsa {N['sv_varied_usual_drop1000_coordinated']}. Az katılımda basit kaydırma da işe yarıyor; katılım arttıkça koordinasyon gerekiyor. İstediğimiz şey yirmi hanelik, dört haftalık bir pilot. Bunlar simülasyon; gerçek etkiyi pilotta ölçeceğiz. Teşekkürler."

---

## 60 saniyelik demo (tıklama sırası, çevrimdışı HTML)

| Süre | Tıklama | Söylenecek |
|---|---|---|
| 0:00–0:10 | Sayfa açık: "Siz olsanız makineyi ne zaman çalıştırırdınız?" | "Bu Fransa'da gerçek bir hane. Makine her akşam 18.00'de çalışıyor; puant 17.00–22.00." |
| 0:10–0:25 | Test günü: **14.04.2010** | "Gece yarısı tahmini: öneri 22.00. Puant dışı ve evin tahmini tepesi yükselmiyor." |
| 0:25–0:40 | "Sizin tercihiniz" → **22.00**, sonra **Gerçek ölçümleri göster** | "Öneriyi kabul ettiniz. Gerçek ölçümleri gösteriyorum: 22.00'de evin tepesi değişmedi, iki kilovatsaat puanttan çıktı." |
| 0:40–0:55 | Test günü: **17.06.2010** | "Bugün öneri her zamanki saat: 22.00 tahmini tepeyi yükseltecekti. Uygulama seçici." |
| 0:55–1:00 | Aşağı kaydır: "Dağıtım şirketi: 1.000 evde ne değişir?" | "Bin evde, evlerin yarısı katılırsa akşam tepesi bugünden yaklaşık {N['sv_varied_accept_50_drop1000_coordinated']} kilovat düşük (Londra verisi, simülasyon)." |

Yedek: Streamlit uygulamasında **Dağıtım şirketi** sekmesi (katılım oranını değiştirin), **Akşam puantı: tek ev** sekmesi, **Kendi verinle dene** → "Sentetik biçim örneğiyle dene".

---

## Jürinin sorabileceği sorular

**1. Random Forest gerçekten gerekli mi?**
Bu hanede, hayır. Random Forest dünün aynı saatine göre hatayı yaklaşık %{N['mae_reduction_pct']} azalttı ({N['mae_previous_day']} → {N['mae_random_forest']} kW). Sonradan eklediğimiz 7 günlük aynı saat medyanı pratikte aynı ({N['mae_same_hour_median_7d']} kW; fark aralığı {N['rf_vs_median_lo']} ile {N['rf_vs_median_hi']} kW) ve eğitim gerektirmiyor. Bu yüzden başka evlere ve pilota medyanla gidiyoruz; Almanya'daki altı evde de medyan dünün aynı saatinden daha isabetliydi.

**2. Gelecekteki verinin modele sızmasını nasıl engellediniz?**
Tahmini gece 00.00'da veriyoruz; her girdi en az 24 saat geride ve kaydırmalar satır sayısıyla değil saatle yapılıyor. Veriyi günlere göre kronolojik böldük, modeli testte hiç güncellemedik. Kanıt: test gününün ve sonrasının ölçümlerini rastgele değerlerle değiştirdik, hiçbir tahmin ya da tavsiye değişmedi; demonun gece yarısı ekranı ve indirilen CSV de değişmiyor. Gerçek veride {N['checks_passed']} kontrolün hepsi geçti.

**3. Bu elektrik ya da para tasarrufu sağlıyor mu?**
Enerji tasarrufu yok: makine her planda aynı 2 kWh'i tüketiyor, değişen yalnızca saati. Fatura için örnek hesap: EPDK'nın 4 Nisan 2026 tarifesinde çok zamanlı mesken için puant {N['tl_puant']}, gece {N['tl_gece']} TL/kWh (vergiler hariç); puanttan geceye kayan her kWh {N['tl_diff']} TL daha ucuz. Almanya simülasyonunda bu, hane-günü başına yaklaşık {N['tl_de_flex']} TL eder. Tek zamanlı tarifedeki hanede fark yok; günde 8 kWh'e kadar tek zamanlı fiyat ({N['tl_single_low']} TL) gece fiyatından bile düşük. Hiçbir faturayı gözlemedik. Asıl değer dağıtım şirketi tarafında: puant yükü ve evlerin toplam tepesi. Karbon için dürüst cevap: hesapladık ve olumlu çıkmadı. EPİAŞ'ın bir yıllık saatlik üretim verisinde ({N['co2_hours']} saat; IPCC yaşam döngüsü katsayıları) akşam puantının ortalama yoğunluğu {N['co2_puant']}, 22.00–24.00'ün {N['co2_gece']} g CO₂e/kWh. Puanttan geceye kayan her kWh {N['co2_delta']} g, yani iklim için pratikte nötr; çünkü gece doğal gazın payı (%{N['co2_gas_puant']} → %{N['co2_gas_gece']}) azalıyor, kömür ve linyitin payı (%{N['co2_coal_puant']} → %{N['co2_coal_gece']}) artıyor; hidro iki pencerede de aynı (%{N['co2_hyd_puant']}). Daha düşük akşam tepesinin değeri karbon değil: kayıplar (kayıp göstergesi saatler farklıyken %{N['sv_varied_usual_loss_coordinated']}, herkes 18.00'deyken %{N['co_loss_coordinated']} düşük) ve tepe kapasitesi. Sınır: tabloda yalnızca lisanslı üretim var, lisanssız güneş yok; bu yüzden "öğlen daha temiz" diyemiyoruz.

**4. Neden basit bir zamanlayıcı yetmiyor?**
Sabit bir 22.00 zamanlayıcısı daha çok enerji kaydırır, ama herkes aynı zamanlayıcıyı kullanırsa yük 22.00'de toplanır. Londra'da evlerin her zamanki saatleri farklıyken bu, 100 evlik grubun tepesini bugünkünden yükseltti ({N['sv_varied_usual_peak_usual']} → {N['sv_varied_usual_peak_timer']} kW). İlk 1.000 evde esneklik kuralı tek başına zamanlayıcıdan iyiydi ({N['lcl_peak_flexibility']} / {N['lcl_peak_timer']} kW), ama saatleri rastgele dağıtmak biraz daha düşük tepe veriyordu ({N['lcl_peak_random_all']} kW) ve puanttan çok daha az yük kaydırıyordu. Bu yüzden ikisini birleştirdik: evleri, tahmine göre kendi en yüksek saatlik tüketimlerini artırmayan saatler arasında dağıtan koordineli öneri. Tahmin kullanmadan evleri eşit dağıtmak da denendi; koordineli öneri ondan {N['sv_base_gap_even']} kW daha düşük tepe verdi. Yeni 1.000 evde, önceden yazılmış testte grubun tepesi {N['co_peak_coordinated']} kW'a indi (rastgele {N['co_peak_random_all']}, zamanlayıcı {N['co_peak_timer']} kW) ve puanttan rastgeleye göre %{N['co_shift_vs_random_pct']} daha çok yük kaydı.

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


**10. Az ev katılırsa ne olur?**
Bunu sonradan ayrıca denedik (Ek 10). Katılım düşükken (%30; herkes 18.00'deyse %50) koordineli öneri tek başına esneklik kuralıyla aynı sonucu veriyor; katılan evlerin hepsini 22.00'ye almak grubun tepesini eşit ya da biraz daha çok düşürüyor ({N['sv_varied_accept_30_peak_timer']} / {N['sv_varied_accept_30_peak_coordinated']} kW, saatler farklıyken), ama evin kendi en yüksek tüketimini gözetmiyor. Katılım %50'ye çıkınca koordineli öneri öne geçiyor ({N['sv_varied_accept_50_peak_coordinated']} / {N['sv_varied_accept_50_peak_timer']} kW), %100'de herkesin 22.00'si tepeyi bugünden yükseltiyor. Yani koordinasyonun değeri katılımla büyüyor; pilotta önce kabul oranını ölçeceğiz.

**11. "Önceden yazılmış test" nasıl doğrulanır?**
Protokol, sonuçtan önce ayrı bir commit olarak kaydedildi ve GitHub'a sonuç commit'inden 11 dakika önce gönderildi; protokol metni sonuç dosyasının içinde de duruyor. Ayrıntı ve commit numaraları `docs/ON_KAYIT.md`. Jüri isterse özel depoya okuma erişimi verebiliriz.

**12. Demoda 14.00 tarife açısından daha ucuz değil mi?**
Evet, ve bunu saklamıyoruz. Gündüz senaryosu yalnızca evin kendi günlük tepesine bakıyor: 16.00 çevrimi 16.00–18.00 arası çalışır ve bir saati puanta girer ({N['tl_cycle_16']} TL), 14.00 çevrimi tamamen gündüzdedir ({N['tl_cycle_14']} TL, çok zamanlı tarife, vergiler hariç). O gün 14.00 evin tepesini yükseltirdi ama faturayı düşürürdü. Bu yüzden şebeke ve fatura hedefini ayrı kurduk: esneklik kuralı puanta göre çalışır ve evin tepesini tahmine göre yükseltmeyen saatleri seçer. Üründe iki hedef birlikte gösterilir, hane seçer.

---

Yedek cevap: **"MAE ne demek?"** Tahminin her saatte ortalama kaç kilovat yanıldığı. {N['mae_random_forest']} kW, bu evin ortalama {N['mean_hour_kw']} kW'lık tüketimine göre hâlâ büyük bir hata; tek bir evin talebi çok oynak.
"""


def write_texts(N) -> None:
    config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    (config.SUBMISSION_DIR / "proje_aciklamasi.md").write_text(portal_text(N), encoding="utf-8")
    (config.SUBMISSION_DIR / "demo_konusma_metni.md").write_text(script_text(N), encoding="utf-8")
