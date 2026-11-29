# Deney veri setleri

`run_benchmarks.py` iki veriyle çalışır:

| `--dataset` | Ne | İndirme |
|---|---|---|
| `synthetic` (varsayılan) | Kodun ürettiği 4 kiosklu sentetik veri | Gerekmez |
| `shanghaitech` | ShanghaiTech Campus, AlphaPose ile çıkarılmış iskeletler | Aşağıda |

## ShanghaiTech Campus (iskelet verisi)

Ham videoları indirip iskelet çıkarmak yerine, STG-NF çalışmasının (Hirschorn & Avidan, ICCV 2023)
paylaştığı hazır iskelet verisini kullanıyoruz.

1. Veriyi indir: https://github.com/orhir/STG-NF adresindeki README'de "Data Directory" başlığı altındaki
   Google Drive bağlantısı.
2. Arşivi aç ve içindeki `ShanghaiTech` klasörünü şuraya koy:

```
experiments/data/ShanghaiTech/
├── gt/test_frame_mask/      01_0014.npy ...  (kare başına 0 = normal, 1 = anormal)
└── pose/
    ├── train/               01_001_alphapose_tracked_person.json ...
    └── test/                01_0014_alphapose_tracked_person.json ...
```

`experiments/data/` klasörü `.gitignore`'da, yani veri GitHub'a gönderilmez.

3. Çalıştır (`edge-node/.venv` ortamı açıkken, repo kök klasöründen):

```
python experiments/run_benchmarks.py --dataset shanghaitech
```

Çıktılar `experiments/outputs/` altına `_shanghaitech` ekiyle yazılır; sentetik sonuçların üzerine yazmaz.

## Nasıl kullanılıyor?

- **Eklemler:** COCO-17 formatının ilk 13 noktası, kioskta MediaPipe'tan aldığımız 13 eklemle aynı.
  Bu noktalar kioskun `FeatureWindowBuilder` sınıfından geçirilir, yani model kioskta gördüğü formatın aynısını görür.
- **2D veri:** ShanghaiTech'te derinlik yok, `z = 0` alınır. AlphaPose güven skoru `visibility` olarak kullanılır.
- **Kiosklar:** 13 sahne, 4 sanal kioska dağıtılır (sahne 1, 5, 9, 13 → kiosk 0 ...). Her sahnenin kamera açısı
  farklı olduğu için bu, federe öğrenme için doğal bir non-IID dağılım verir.
- **Pencereler:** 30 kare. Eğitimde 6 karede bir, testte 15 karede bir pencere alınır.
  Test penceresinin etiketi, ortadaki karenin etiketidir.
- **Boyut sınırı:** CPU'da makul sürede bitmesi için kiosk başına en fazla 2000 eğitim penceresi rastgele seçilir
  (`--max-train-per-site`, `--seed`). Test kümesi alt örneklenmez, çünkü kare bazında değerlendirmede her kare gerekir.
- **Kare bazında değerlendirme:** ShanghaiTech'in etiketi kareye aittir. Her karenin skoru, o karedeki kişilerin
  pencere skorlarının en yükseğidir; AUC bu kare skorlarıyla hesaplanır (literatürdeki standart yöntem).
- **`--global-motion`:** Hızı, kişinin sahnedeki gerçek yer değiştirmesinden (boyuna bölünerek) hesaplar.
  Koşma ve bisiklet gibi anomaliler için gerekli. Kioskta bu seçenek kapalıdır.

## Önemli not (makale için)

Değerlendirme literatürdeki gibi kare düzeyindedir. Yine de eğitim kümesi alt örneklendiği ve skorlar
yumuşatılmadığı (ör. Gauss filtresi) için STG-NF gibi çalışmaların sayılarıyla birebir aynı koşulda değildir.
Makalede bunu belirtmek gerekir.

UR Fall Detection şimdilik eklenmedi: hazır iskelet verisi olmadığı için önce videolardan MediaPipe ile iskelet
çıkarmamız gerekiyor (sonraki adım).
