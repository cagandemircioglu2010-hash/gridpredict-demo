# Kendi verinle dene: dosya biçimi

`ornek_sayac_verisi_SENTETIK.csv` **sentetik** bir biçim örneğidir: gerçek bir haneye ait değildir, rastgele sayılarla (sabit tohum) üretilmiştir ve yalnızca dosyanın nasıl görünmesi gerektiğini gösterir. Bu dosyadan çıkan tavsiye hiçbir şey kanıtlamaz.

## Sütunlar

| Sütun | Anlamı |
|---|---|
| `timestamp` | Yerel saat, `YYYY-AA-GG SS:DD` (ör. `2026-11-21 14:00`); saniye isteğe bağlı. Her satır **o saatten başlayan 60 dakikayı** temsil eder: `14:00` satırı 14.00–15.00 arasıdır. Zaman damgası saat başı olmalı. |
| `power_kw` | O saatin **ortalama gücü** (kW). Saatlik veride bu sayı, o saatte kullanılan kWh ile aynıdır. Watt (W) değil, kilowatt (kW). |

## Kurallar

- Ayraç virgül (`,`) ve ondalık nokta (`0.85`) ya da ayraç noktalı virgül (`;`) ve ondalık virgül (`0,85`).
- **Eksik saat:** satırı hiç yazmayın ya da `power_kw` hücresini boş bırakın. Eksik saatler doldurulmaz, tahmin uydurulmaz.
- Her saat bir kez yer almalı. Saat dilimi eki (`+03:00`, `Z`) kullanmayın. Türkiye 2016'dan beri yaz saati uygulamıyor; başka ülkelerin 23 ya da 25 saatlik geçiş günleri desteklenmez.
- Negatif değer (ör. güneş paneli ihracatı), sonsuz değer ve 50 kW'tan büyük saatlik ortalama reddedilir.
- En az 7 günlük veri gerekir. Yarının tahmini, son 7 günün **aynı saatinin medyanıdır**; her saat için en az 4 geçerli değer gerekir. Yeterli değer yoksa demo nedenini söyler ve her zamanki saati yedek karar olarak gösterir.

## Gizlilik

Yüklenen dosya yalnızca açık tarayıcı oturumunun belleğinde işlenir. Diske, `outputs/` klasörüne, raporlara ya da teslim ZIP'ine yazılmaz; sayfayı kapatınca kaybolur. Çıkan tavsiye **doğrulanmamış bir tahmindir**: o hane için hiçbir doğruluk ölçümü yapılmamıştır.
