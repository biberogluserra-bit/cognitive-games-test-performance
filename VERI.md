# Veri sözlüğü ve denetim

[OSF kaydı](https://doi.org/10.17605/OSF.IO/HDGMB) · [CSV dosyası](https://osf.io/download/yzax7/) · [Çalışma](https://doi.org/10.1371/journal.pone.0281095)

Kaynak dosya `CT_DR_functions 6-2-2022.csv` adını taşır. Betik bunu `data/raw/osman.csv` olarak kaydeder. Her satır bir katılımcının ilk iki ölçümünü içerir. Denetlenen dosya 44.622.418 bayt, 213.569 satır ve 19 sütundan oluşur. SHA-256 değeri aşağıdadır.

```text
27f69bf725d7e6b8d053a3afce236abce6d3c7766b38d67d0059d13e5882347b
```

| Değişken | Açıklama |
| --- | --- |
| user_id | Kullanıcı kodu. Tekillik ve eğitim ile sınama gruplarının ayrılığı için kontrol edilir. |
| age, age_group | Yaş ve yaş grubu |
| gender, education | Cinsiyet ve eğitim kodları. Ana modellerde eksikler ayrı kategoriye alınır. |
| games_preT1, games_preT1_cat | İlk testten önceki toplam oyun sayısı ve kategorisi |
| games_T1T2 | İki test arasındaki oyun sayısı |
| GI1, GI2 | İlk ve ikinci değerlendirmedeki birleşik test puanları |
| GI_change | İkinci puandan ilk puan çıkarıldığında bulunan değişim |
| change_nrm_AR, change_nrm_GR | Aritmetik ve dilbilgisel akıl yürütme değişimleri |
| change_nrm_FVMS, change_nrm_RVMS | İleri ve geri görsel bellek değişimleri |
| change_nrm_DSC, change_nrm_PM | Sayı ve sembol eşleştirme ile matrislerle problem çözme değişimleri |
| change_nrm_TMA, change_nrm_TMB | İz sürme A ve B görevlerindeki değişimler |

## Sonuçları okuma

Ana örnekleme `games_preT1 <= 25` koşuluyla 107.005 kişi girer. 02, işlenmiş veriyi yerel olarak `data/processed/` dizininde üretir. Bu dosyalar ve kimlikler depoda paylaşılmaz.

- 01–06 aşamalarında üretilen CSV tablolarında sütunlar virgülle, ondalıklar noktayla ayrılır. Diğer tablolar noktalı virgül ve ondalık virgül kullanır.
- 09 tablosunda verilen %95 güven aralıkları, her bir 353 ve 104 oyun farkı için ayrı HC3 aralıklarıdır. Tablonun son sekiz satırındaki aralıklar çoklu karşılaştırma için düzeltilmemiştir. Düzeltilmiş p değerleri için 02'nin `ols_beceriler.csv` dosyasına bakın.
- 06 tablosundaki 0 değerli ampirik p, ilgili kuyrukta gözlem olmadığını belirtir. 07 klasöründe küçük kuyruğa bir eklenerek yapılan kontrol de bulunur. Dilbilgisel akıl yürütme logaritmik analize dahildir. Üstel eğrinin uyumu zayıf olduğu için yedi görev arasındaki ikili kıyaslamaya dahil edilmez.
- 03'teki tüm örneklem çapraz doğrulamasının ilk katı test grubuyla örtüşür. 05 ayrıca yalnızca eğitim grubunu kullanarak çapraz doğrulama yapar. 08'deki hata farklarının güven aralığı sabit modeller için hesaplanır.
- `Makale_Sonuc_Kontrolu.csv` raporda kullanılan 18 sonucun sabit karşılaştırma tablosudur. Tekrar çalıştırma sırasında bu tablo değişmez.

