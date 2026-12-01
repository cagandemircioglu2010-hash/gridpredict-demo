Test dönemi: 2010-04-14 – 2010-11-26; 4904 uygun saat, 186 tam gün.

| Yöntem | Tür | Saatlik MAE (kW) | Tepe saati isabeti (%) | İsabet / gün | Ort. tepe düşüşü, yayımlanan kural (kW) | İyileşen/aynı/kötüleşen gün |
|---|---|---|---|---|---|---|
| Dünün aynı saati | önceden ilan edilen taban | 0.509 | 28.0 | 52/186 | -0.023 | 44/81/61 |
| Geçen haftanın aynı saati | önceden ilan edilen taban | 0.549 | 21.5 | 40/186 | -0.037 | 43/82/61 |
| Son 7 gün ortalaması | geriye dönük kıyas (v1.2) | 0.431 | 33.3 | 62/186 | -0.007 | 29/113/44 |
| Son 7 gün medyanı | geriye dönük kıyas (v1.2) | 0.423 | 32.8 | 61/186 | -0.02 | 33/108/45 |
| Random Forest | önceden ilan edilen ana model | 0.423 | 36.6 | 68/186 | -0.019 | 28/121/37 |
| Random Forest+ (keşif) | keşif | 0.409 | 33.3 | 62/186 | -0.016 | 34/110/42 |

Önceden ilan edilen karşılaştırma: dünün aynı saati, geçen haftanın aynı saati ve Random Forest. Son 7 gün ortalaması ve medyanı v1.2'de, test sonuçları bilindikten sonra eklenen geriye dönük kıyaslardır; Random Forest+ yalnızca keşif amaçlıdır. Tüm yöntemler aynı saatlerde değerlendirildi.
