# Kentsel Alanlarda Hastane Erişimi: Bilimsel ve Etik Rapor
Zeynep
2026-12-14

# 1. Giriş

Bu çalışma, TidyTuesday’in 29 Eylül 2026 haftasındaki *Health Metrics in
Urban Centres Worldwide* veri setini kullanarak kentsel alanlarda
hastaneye yakınlığı inceler. Kaynak, Avrupa Komisyonu Ortak Araştırma
Merkezi’nin Küresel İnsan Yerleşimleri Katmanı Kentsel Merkezler
Veritabanı’dır (GHS-UCDB). Veri; nüfus, yüzölçümü, gelir grubu, BM
bölgesi, hastane ve eczane arzı ile erişim göstergelerini içerir.

Araştırma soruları: (1) Nüfus, alan, gelir, bölge ve kaydedilmiş sağlık
altyapısı hastaneye 1 km içinde erişen nüfus payını ne ölçüde tahmin
eder? (2) Kentsel alanlar sağlık altyapısı ve erişim bakımından anlamlı
kümelere ayrılabilir mi? Bir kilometre yakınlık göstergesi gerçek
seyahat süresi, hizmet kalitesi veya karşılanabilirlik ile aynı şey
değildir.

# 2. Veri anlama ve keşif

## Genel bakış

Dosyada 11422 satır, 17 değişken ve 0 yinelenen kayıt vardır. Hastane
erişim payı 6434 kentte gözlenmiştir. Değişken bazında eksiklikler ve
tipler aşağıda gösterilir.

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | Gösterge        | Değer |
|-----|-----------------|-------|
| 0   | Satır           | 11422 |
| 1   | Değişken        | 17    |
| 2   | Yinelenen satır | 0     |
| 3   | Eksik hücre     | 70536 |

</div>

Sağlık tesisi ölçümlerindeki eksikler küçük ve rastgele bir boşluk
olarak varsayılamaz. Eksik kayıt tesis yokluğunu göstermeyebilir; veri
kapsamı ve haritalama yoğunluğunu yansıtabilir. `final_project.qmd`
eksikliği, sonuç dağılımını, gelir grubu farklarını ve sayısal
ilişkileri grafiklerle inceler.

## EDA yaklaşımı ve bulgular

Eksik değer çubuk grafiği hangi göstergelerin ne ölçüde kapsandığını;
histogram hastane erişim payının dağılımını; gelir grubu kutu grafiği
gruplar arasındaki örtüşmeyi; korelasyon ısı haritası sayısal
özelliklerin birlikte değişimini gösterir. Bu grafikler örüntüleri
tanımlamak ve dönüşüm/modelleme kararlarını gerekçelendirmek için
kullanılır. Korelasyonlar nedensellik kanıtı değildir.

# 3. Veri temizleme ve özellik üretimi

`clean_data()` yinelenen kent kimliklerini, pozitif olmayan nüfus/alan
kayıtlarını ve erişim payı aralıklarını denetler; kategorik metinleri
standartlaştırır. Eksik sağlık göstergeleri ham temizleme aşamasında
sıfır yapılmaz. `feature_engineering()` log nüfus/alan, nüfus yoğunluğu,
100 bin kişi başına tesis, gelir sırası ve erişim sınıfı üretir;
hastane, eczane, erişim payı ve gelir eksikliğini ayrı bayraklarla
gösterir. Model ön işlemesinde sayısal eksikler yalnızca eğitim
verisinin medyanıyla doldurulur; böylece test verisi eğitim dönüşümüne
bilgi sızdırmaz.

# 4. Denetimli öğrenme — regresyon

## Görev ve yaklaşım

Hedef, `HL_SHP_HOS_2025` değişkenidir: nüfusun hastaneye 1 km içinde
erişen yüzdesi. Nüfus ve alan ölçeği, yoğunluk, kaydedilmiş tesis arzı,
gelir, BM bölgesi ve eksiklik göstergeleri kullanılır. `HL_POP_HOS_2025`
sonuçla doğrudan matematiksel ilişki taşıdığı için dışarıda bırakılır.
Sabit tohumla %80/%20 eğitim-test ayrımı ve doğrusal regresyon
uygulanır.

## Sonuçlar ve yorum

Öneri 14 Aralık 2026 tarihinde onaylandı ve modeller bu tarihten sonra
çalıştırıldı. Test performansı aşağıdaki tabloda ve sonraki bölümlerde
değerlendirilir.

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | Görev         | Sonuç                                             |
|-----|---------------|---------------------------------------------------|
| 0   | Regresyon     | R²=0.571; RMSE=13.59; test n=1287                 |
| 1   | Sınıflandırma | Doğruluk=0.688; makro F1=0.693; ROC-AUC=0.856     |
| 2   | Kümeleme      | Seçilen k=10; BIC=-118275.6; Calinski–Harabasz... |

</div>

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|              | precision | recall | f1-score | support  |
|--------------|-----------|--------|----------|----------|
| low          | 0.638     | 0.794  | 0.707    | 364.000  |
| medium       | 0.761     | 0.582  | 0.660    | 636.000  |
| high         | 0.649     | 0.787  | 0.712    | 287.000  |
| accuracy     | 0.688     | 0.688  | 0.688    | 0.688    |
| macro avg    | 0.683     | 0.721  | 0.693    | 1287.000 |
| weighted avg | 0.701     | 0.688  | 0.685    | 1287.000 |

</div>

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | Kent | Hastane_erisimi_ort | Eczane_erisimi_ort | Hastane_erisimi_eksik | Eczane_erisimi_eksik |
|----|----|----|----|----|----|
| Küme |  |  |  |  |  |
| 0 | 759 | 33.806 | 16.486 | 0.000 | 0.000 |
| 1 | 5039 | 7.005 | 5.669 | 0.967 | 0.997 |
| 2 | 1893 | 28.360 | 2.807 | 0.000 | 0.979 |
| 3 | 1024 | 62.584 | 3.518 | 0.000 | 0.986 |
| 4 | 148 | 5.704 | 30.168 | 0.764 | 0.000 |
| 5 | 482 | 31.883 | 7.785 | 0.000 | 0.000 |
| 6 | 125 | 45.612 | 68.840 | 0.000 | 0.000 |
| 7 | 545 | 32.934 | 26.741 | 0.000 | 0.000 |
| 8 | 337 | 39.009 | 45.801 | 0.000 | 0.000 |
| 9 | 1070 | 22.260 | 0.087 | 0.000 | 0.996 |

</div>

Sabit tohumlu 80/20 ayrımında 1287 test kenti değerlendirilmiş;
regresyon $R^2$ 0.571, RMSE 13.59 yüzde puan bulunmuştur. Bu sonuçlar
tahmin sinyali gösterse de nedensel ilişki veya tüm kent gruplarında
eşit performans anlamına gelmez.

# 5. Denetimli öğrenme — sınıflandırma

Hastane erişim sınıfları düşük (\<%20), orta (%20–%50, sınırlar dahil)
ve yüksek (\>%50) olarak tanımlanmıştır. Sınıf ağırlıklı lojistik
regresyon ve tabakalı ayrımda doğruluk 0.688, makro F1 0.693 ve ROC-AUC
0.856 elde edilmiştir. Sınıf bazlı ölçütler düşük/yüksek sınıfların
recall değerlerinin yaklaşık 0.79; orta sınıfın recall değerinin
yaklaşık 0.58 olduğunu gösterir. En çok karışıklık orta sınıfta görülür;
genel doğruluk sınıf hatalarının maliyetini tek başına yansıtmaz.

# 6. Denetimsiz öğrenme — kümeleme

Kümeleme; log dönüşümlü nüfus/alan/tesis arzı, erişim payları ve
hastane/eczane ölçüm kapsamı bayraklarını kullanır. Ortak kovaryanslı
Gauss karışımları k=2–10 için karşılaştırılmıştır. BIC bu aralıkta en
düşük değerini k = 10 noktasında almıştır; seçim üst sınıra denk geldiği
için optimum küme sayısı belirlenmiş sayılmaz. Daha geniş aralık ve
kovaryans varsayımı denemeleri de bileşen sayısının sınırda
kalabildiğini gösterdi. Calinski–Harabasz skoru 3074.9 olup aynı k ile
K-ortalama bölümlemesine aittir. Küme profilleri erişim kadar ölçüm
kapsamı farklılıklarını da yansıtır; kararlı sağlık sistemi tipolojileri
olarak yorumlanmamalıdır.

# 7. Hata analizi ve sınırlılıklar

Sağlık tesisi sayımları 2024, bazı erişim göstergeleri 2025 yılına
aittir. Bir kilometre tamponu yol ağını, seyahat süresini, kapasiteyi,
kaliteyi ve maliyeti ölçmez. Eksik tesis kayıtlarının gelir ve
coğrafyayla ilişkili olması olasıdır; medyan doldurma bu yanlılığı
ortadan kaldırmaz. Rastgele kent bazlı test ayrımı aynı ülkeden benzer
kentleri eğitim ve test kümelerine dağıtabilir; ülke bazlı mekânsal
doğrulama daha güçlü bir sonraki adımdır. Kümeleme BIC’sinin aralığın
üst ucunda iyileşmesi K seçiminin aday aralığına ve kovaryans
varsayımına duyarlı olduğunu gösterir.

Regresyonda test hatası 13.59 yüzde puandır; artıklar uç değerlerde
ayrıca incelenmelidir. Sınıflandırmada orta erişim sınıfı recall değeri
düşüktür ve karışıklık matrisi bu sınıftaki hataları görünür kılar.
Kümeleme K seçimi aralık sınırında olduğundan bileşen sayısı kararlı
değildir. Bu nedenle modelin başka ülke veya dönemlere genellenebilir
olduğu iddia edilmemelidir.

# 8. Etik ve toplumsal değerlendirme

Veri, kalite kontrolünden geçmiş kentsel merkezleri kapsar; küçük
yerleşimler ve iyi haritalanmamış tesisler daha az temsil edilebilir.
Eksik sağlık kaydını sıfır hizmet olarak yorumlamak, düşük gelirli veya
dijital haritalaması zayıf bölgeleri olduğundan daha yetersiz
gösterebilir. Tersine, model tahminini klinik yatırımını reddetmek için
kullanmak mevcut eşitsizliği büyütebilir.

Sorumlu kullanım, ölçümleri “gerçek erişimin tamamı” değil, veride
ölçülebilen coğrafi yakınlık olarak sunmayı; eksiklik bayraklarını ve
belirsizliği raporlamayı; sonuçları kaynak tahsisi veya kentleri
damgalamak için tek başına kullanmamayı gerektirir. İlişkisel model
sonuçları gelirin nedensel etkisi olarak yorumlanmamalıdır.

# 9. Sonuç ve sonraki adımlar

Bu çalışmada regresyon ve sınıflandırma, hastane yakınlığıyla ilgili
tahmin sinyali yakaladı; sınıflandırmada orta erişim sınıfı daha zor
ayrıldı. Kümeleme, ölçüm kapsamının kent gruplarını
biçimlendirebildiğini ve seçilen K’nın kararlı olmadığını gösterdi.
Sonuçlar erişim eşitsizliğinin nedensel açıklaması değildir. Sonraki
adımlar; ülke bazında mekânsal doğrulama, ağ tabanlı seyahat süresi,
tesis kapasitesi ve küme sayısının duyarlılık analizidir.

# Kaynakça

TidyTuesday. (2026, 29 Eylül). *Health metrics in urban centres
worldwide*.
<https://github.com/rfordatascience/tidytuesday/tree/main/data/2026/2026-09-29>

Rivero, I. M. ve diğerleri. (2026). *GHS-UCDB R2024A — GHS Urban Centre
Database 2025*. Avrupa Komisyonu, Ortak Araştırma Merkezi.
<https://doi.org/10.2905/1a338be6-7eaf-480c-9664-3a8ade88cbcd>
