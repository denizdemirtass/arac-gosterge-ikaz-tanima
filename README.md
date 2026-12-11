# 🚗 Araç Gösterge Paneli (Dashboard) İkaz Işığı Tanıma ve Arıza Rehberi

Derin Öğrenme dersi dönem projesi kapsamında geliştirilen bu uygulama; araç gösterge panelinde yanan uyarı/arıza ışıklarını **CNN (MobileNetV2)** mimarisi ve **Sentetik Kadran/Perspektif Artırma** teknikleriyle tanır, **Grad-CAM** ısı haritası ile hız kadranı yerine ikona odaklandığını kanıtlar ve sürücüye arızanın **aciliyet seviyesini** sunar.

## 👥 Grup Üyeleri
* **Deniz Demirtaş** - `24120205060` 
* **Ali Buğrahan İpek** - `24120205025` 
* **Mustafa Berkay Çulha** - `24120205058` 

---

## 📊 1. Veri Seti ve Ön İşleme (Slayt 1–2 İçin)
* **Kaynak:** Roboflow Universe (`Car Dashboard Icons` — 10 Sınıf, toplam **5.392** etiketli ikon).
* **Sınıf Dengesi:** Her sınıfta 503–573 arası örnek bulunmakta olup sınıf dengesizliği (*class imbalance*) yoktur.
* **Veri Ayrımı (Fotoğraf bazlı, sızıntısız):** Eğitim: **4.252** | Doğrulama: **561** | Test: **579**

![Örnek İkonlar](outputs/ornek_ikonlar.png)

### Sentetik Perspektif, Parlama ve Gerçekçi Siyah Kadran Simülasyonu (Slayt 5–6 İçin)
Açık kaynak veri setlerindeki düz renkli arka planlar ile gerçek araçlardaki koyu kadranlar arasındaki alan farkını (*domain gap*) ve renk ezberini çözmek için:
1. **`RealisticDarkDashboardTransform`:** Yapay arka planları gerçekçi siyah kadrana, LED ışık halesine ve beyaz hız/devir çizgilerine dönüştürür.
2. **`SyntheticDashboardGlare` & `RandomPerspective`:** Kadran camı parlaması ve çekim açısı bozulmasını simüle eder.
3. **`Hue Jitter` & `RandomGrayscale`:** Modelin renge değil doğrudan **ikon geometrisine** odaklanmasını sağlar.

![Perspektif ve Parlama](outputs/augmentation_ornekleri.png)
![Gerçekçi Kadran Simülasyonu](outputs/gercekci_kadran_aug.png)

---

## 🧠 2. Mimari Karşılaştırması ve Sonuçlar (Slayt 7–8 İçin)

| Model Mimarisi | Yaklaşım | Kayıp Fonk. / Optimizasyon | Test Accuracy | Test Macro F1 |
| :--- | :--- | :--- | :---: | :---: |
| **Custom CNN (4 Blok)** | Sıfırdan Eğitim (Baseline) | CrossEntropy / Adam (`lr=1e-3`) | **%68.05** | **%68.22** |
| **MobileNetV2** | Transfer Learning | CrossEntropy / Adam (`lr=3e-4`) | **%98.10** | **%98.17** |

* **Mimari Gerekçesi:** *Depthwise Separable Convolution* yapısı sayesinde düşük parametre sayısıyla mobil cihazlarda ve araç içi gömülü sistemlerde gerçek zamanlı çalışmaya en uygun CNN mimarisidir.
* **Hata Analizi:** 579 test görselinde en anlamlı karışıklık yalnızca 2 örnekte **Fren Sistemi `((!))`** ile **Düşük Lastik Basıncı `(_!_)`** arasında görülmüştür; her iki ikon da yuvarlak parantez hatları ortasında ünlem (`!`) işareti taşımaktadır.

![Model Karşılaştırması](outputs/model_karsilastirma.png)
![Karmaşıklık Matrisi](outputs/confusion_matrix.png)

---

## 🔍 3. Açıklanabilir Yapay Zeka — Grad-CAM (Slayt 9 İçin)
Modelin karar verirken kadran çizgilerine veya arka plana değil, doğrudan yanan ikaz ışığına odaklandığı **Grad-CAM** ısı haritalarıyla kanıtlanmıştır:

![Grad-CAM Analizi](outputs/gradcam_kanit.png)

---

## 🚀 Kurulum ve Canlı Demo (Slayt 9–10)
1. Bağımlılıkları yükleyin: `pip install -r requirements.txt`
2. `Derin Ogrenme.ipynb` dosyasını Google Colab (T4 GPU) üzerinde çalıştırın (veya `models/best_MobileNetV2_RealDash.pth` ağırlığını yükleyin).
3. Son hücredeki **Gradio** arayüzüne gerçek bir kadran fotoğrafı yükleyerek canlı arıza analizini test edin.
