# Dijital oyunlar ve bilişsel test performansı

**Daha çok bilişsel oyun oynayan yetişkinler, oyunlardan ayrı bir testte daha fazla ilerliyor mu?** Bu proje, oyun sayısıyla ortalama puan değişimi arasındaki ilişkiyi ve oyun sayısının bireysel tahmine katkısını ayrı ayrı inceler.

**Sevim Serra Biberoğlu** · Uygulamalı Veri Bilimi · Python, istatistiksel modelleme ve makine öğrenmesi

## Bulgular

| Soru | Hesap | Sonuç |
| --- | --- | --- |
| İlk ve ikinci ölçüm arasında ortalama puan ne kadar değişti? | 105,50 − 102,09 | **+3,41 puan** |
| Başlangıç bilgileri aynı tutulduğunda 353 ve 104 oyun için beklenen artışlar ne kadar farklı? | 3,96 − 2,97 | **+0,99 puan** (%95 GA 0,95–1,03) |
| Oyun sayısını bilmek Ridge modelinin ortalama mutlak hatasını ne kadar azalttı? | (5,1729 − 5,1097) / 5,1729 × 100 | **%1,22** |

![Oyun sayısına göre beş gruptaki ortalama puan değişimi. En az oynayan grupta 2,03 ve en çok oynayan grupta 4,44 puan.](sonuclar/oyun_gruplari.png)

Grafikteki ortalamalar ham gözlemlere dayanır ve `02_analiz.py` ile üretilir. İlk sütundaki 21.422 kişinin 918'i iki test arasında hiç oyun oynamadı. Bu 918 kişinin puanları yine de ortalama 1,45 arttı. Teste alışma ve kullanıcıların kendi oyun sayılarını seçmesi, puan artışını yorumlarken dikkate alınmalıdır. Çalışma oyunların genel zekâyı artırdığını göstermez.

## Yöntem

- **Örneklem.** Osman ve arkadaşlarının 213.569 kişiyi kapsayan açık verisinden, ilk testten önce en fazla 25 oyun oynayan 107.005 yetişkini seçtim. İki değerlendirme arasında en az on hafta vardı. Yaş grubu analizinde eğitim ve cinsiyet bilgileri tam olan 93.562 kişiyi kullandım.
- **İlişki.** Sekiz görevin bileşik puanındaki değişimi, iki test arasındaki oyun sayısının bir fazlasının iki tabanındaki logaritmasıyla modelledim. Başlangıç puanı, yaş, eğitim, cinsiyet ve önceki oyun deneyimini hesaba kattım. Değişen varyansa karşı HC3 standart hatalarını kullandım.
- **Karşılaştırma.** 104 ve 353 oyun, dağılımın alt ve üst çeyrekleridir. Her katılımcı için yalnızca oyun sayısını değiştirip iki ayrı tahmin yaptım. İki tahmin ortalamasının farkı yaklaşık 0,99 puan oldu. İlk puanı modelden çıkardığımda fark 0,86 puana indi. Esnek eğride 1,23 puana çıktı.
- **Tahmin.** 85.604 kişiyle modelleri eğittim. Eğitimde yer almayan aynı 21.401 kişide ikinci test puanını tahmin ettim. Her yöntemi oyun sayısı olmadan ve oyun sayısıyla karşılaştırdım. Gerçekleşen oyun sayısı ancak dönem sonunda bilinir.

| Model | Oyun sayısı olmadan MAE | Oyun sayısıyla MAE | Hatası azalan kişi oranı |
| --- | ---: | ---: | ---: |
| Ridge | 5,1729 | 5,1097 | %52,95 |
| Random Forest | 5,2153 | 5,1494 | %52,28 |
| HistGradientBoosting | 5,1779 | 5,1165 | %52,51 |

Ridge tahminleri 11.331 kişide gerçek puana yaklaştı, 10.070 kişide uzaklaştı. Ortalama hata yaklaşık 5,11 puan kaldı. Oyun sayısı tek bir kullanıcıya hedef belirlemek için sınırlı bilgi veriyor.

[104 ve 353 oyun karşılaştırması](sonuclar/09_oyun_karsilastirmasi.csv) · [Kişi bazında başarı özeti](sonuclar/kontrol_08/02_A3_ve_kisi_bazinda_hata.csv) · [Doğrulama tablosu](sonuclar/Makale_Sonuc_Kontrolu.csv)

## Çalıştırma

Hazır sonuçlar [sonuclar](sonuclar/) klasöründedir. İncelemek için Python kurulumu gerekmez. Yeniden hesaplamak için projeyi indirin ve arşivden çıkarın. Python 3.12 ile proje klasöründe terminal açın. Denenen ortam Windows ve Python 3.12.10'dur.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe veri_indir.py
.\.venv\Scripts\python.exe calistir.py --hizli
```

### macOS veya Linux

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python veri_indir.py
.venv/bin/python calistir.py --hizli
```

Hızlı yol 01, 08 ve 09'u çalıştırır. **Tüm analizler** için son komuttaki `--hizli` seçeneğini kaldırın. 06 ve 07 adımlarındaki yeniden örnekleme birkaç dakika sürebilir. Yeni sonuçlar `outputs/` altında, grafikler `outputs/figures/` altında oluşur. Hazır tablolar korunur. 08 her çalıştırmada tarihli bir klasör açar. 09 son tamamlanan 08 tablosunu kullanır.

## Veri kaynağı

- Osman, A. M., Jaffe, P. I., Ng, N. F., Kerlan, K. R. ve Schafer, R. J. (2023). [Transfer of learning: Analysis of dose-response functions from a large-scale, online, cognitive training dataset](https://doi.org/10.1371/journal.pone.0281095). *PLOS ONE*, 18(5), e0281095.
- [OSF proje kaydı](https://doi.org/10.17605/OSF.IO/HDGMB) · [Kaynak CSV](https://osf.io/download/yzax7/) · [Değişkenler ve veri doğrulama](VERI.md)

Kişi düzeyindeki kayıtlar dağıtıma dahil edilmedi. `veri_indir.py` dosyayı kaynağından alır ve SHA-256 değerini kontrol eder. Otomatik indirme başarısız olursa aynı CSV’yi içeriğini değiştirmeden `data/raw/osman.csv` konumuna kaydedin. Sonra `veri_indir.py --kontrol` ile doğrulayın.

## Analiz adımları

| Dosya | İşlev |
| --- | --- |
| [01](01_veri_kontrol.py) | Satır sayısı, tekillik ve eksik alanlar |
| [02](02_analiz.py) | Örneklem, grafikler, HC3 regresyonu, sekiz görev ve tahmin modelleri |
| [03](03_ek_analiz.py) | Eğri biçimi, sağlamlık, çapraz doğrulama ve yeniden örnekleme |
| [04](04_makale_replikasyon.py) | Kaynak çalışmadaki üstel modelin yeniden tahmini |
| [05](05_bagimsiz_kontrol.py) | İlk puan, etkili gözlemler, alt örneklemler ve tahmin denetimi |
| [06](06_ek_analiz.py) | Yaş grupları ve görevler için üstel eğriler, 1.000 tekrar |
| [07](07_tekrar_kontrolu.py) | 06 sonuçlarının doğrulanması ve 10.000 tekrarlı duyarlılık analizi |
| [08](08_ek_kontrol.py) | İlk puanın rolü, 5.000 eşleştirilmiş tekrar, kişi bazında hata |
| [09](09_sonuc_dogrulama.py) | Ortalama değişim, 104 ve 353 oyun karşılaştırması, Ridge ve sekiz görev için sayısal kontroller |

Ana modellerin rastgelelik tohumu 20261213'tür. 07 ek kontrolünde 20261214–20261217 tohumlarıyla dört ayrı 2.500 tekrarlı örnekleme yapılır. [Yaş grubu testleri](sonuclar/kontrol_07/06_yas_ortak_test.csv) ve [iki duyarlı karşılaştırma](sonuclar/kontrol_07/05_duyarli_karsilastirmalar.csv) ayrı dosyalardadır.

## Yorum sınırları

Katılımcılar ücretli platform kullanıcılarıdır. Gözlemsel tasarım, ölçülmeyen motivasyon ve teste alışma gibi açıklamaları dışlamaz. Aynı veriyle yapılan tekrar, bağımsız bir örneklemde doğrulama sağlamaz. İki ölçüm, uzun dönemli bir zaman serisi kurmaya yetmez. Çalışma IQ, yapay zekâ kullanımı veya kuşaklar arası zekâ farkını ölçmüyor.

Kod hazırlama ve kontrol sürecinde Claude ve ChatGPT’den yararlanıldı.

