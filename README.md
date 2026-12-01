# GridPredict · canlı demo

Akşam puantını evler arasında akıllıca dağıtan gece tavsiyesi. İlk sekme dağıtım şirketinin ekranıdır: Londra'da 100 evlik
grupların akşam yükü, katılım oranına göre. Bu depo yalnızca çevrim içi demonun çalışması
için gereken dosyaları içerir: Streamlit uygulaması (`app.py`), `gridpredict` paketi, hazır sonuç dosyaları
(`outputs/`) ve sentetik biçim örneği (`samples/`). Model eğitimi ve ham veri bu depoda yoktur.

Yerelde çalıştırmak için:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

Tüm sonuçlar kaydedilmiş gerçek ölçümler üzerinde simülasyondur; TL rakamları EPDK tarifesiyle örnek hesaptır,
ölçülmüş tasarruf değildir.

## Veri ve atıf

- Hebrail, G. & Berard, A. (2006). *Individual Household Electric Power Consumption*. UCI Machine Learning
  Repository. https://doi.org/10.24432/C58K54 · CC BY 4.0
- Open Power System Data (2020). *Household Data*, 2020-04-15 (CoSSMic). CC BY
- Tindemans, S. (2023). *Low Carbon London smart meter data (refactored)*. 4TU.ResearchData.
  https://doi.org/10.4121/fbbe775b-48d8-469f-a39b-b64488bfd6fd.v1 · CC BY 4.0 (UK Power Networks)
- EPİAŞ, *Türkiye Elektrik Piyasası Günlük Raporu* (her ay bir hafta içi gün, Aralık 2025 – Kasım 2026)
- EPDK, *Elektrik Faturalarına Esas Tarife Tabloları*, 4 Nisan 2026

Çağan Demircioğlu · EduCatHub / Enerjisa İklim Değişikliği Hackathonu
