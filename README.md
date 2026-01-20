# Bal Porsuğu Algoritması (HBA) ile Meme Kanseri Özellik Seçimi

Bu proje, **Gögüs Kanseri (Breast Cancer)** veri seti üzerinde **Bal Porsuğu Algoritması (Honey Badger Algorithm - HBA)** kullanarak en önemli özellikleri seçmeyi ve sınıflandırma başarısını optimize etmeyi amaçlamaktadır.

## 🚀 Proje Hakkında

Özellik seçimi (Feature Selection), makine öğrenmesi modellerinin performansını artırmak ve hesaplama maliyetini düşürmek için kritik öneme sahiptir. Bu projede, meta-sezgisel bir optimizasyon yöntemi olan **HBA** kullanılarak 30 özellik arasından en iyi 5, 10, 15 ve 20 özellikten oluşan alt kümeler seçilmektedir.

Seçilen özelliklerin kalitesi ve sınıflandırma başarısı şu metrikler ve algoritmalarla değerlendirilmiştir:

*   **Filtreleme Yöntemleri (Özellik Kalitesi):**
    *   ReliefF
    *   Bilgi Kazancı (Information Gain - Mutual Information)
    *   Ki-Kare (Chi-Square)
*   **Sınıflandırıcılar (Başarı Ölçümü):**
    *   Gaussian Naive Bayes (GNB)
    *   Random Forest (RF)
    *   K-Nearest Neighbors (KNN, n=5)

## 📂 Dosya Yapısı

- `main.py`: Projenin ana Python kod dosyası. Veri yükleme, HBA optimizasyonu, özellik seçimi, sınıflandırma ve raporlama işlemlerini yapar.
- `train.xlsx`: Eğitim veri seti.
- `test.xlsx`: Test veri seti.
- `requirements.txt`: Gerekli Python kütüphaneleri.
- `hba_results_walkthrough.md`: Detaylı analiz sonuçları ve yorumlarını içeren rapor dosyası.
- `*.png`: Analiz sonucu otomatik oluşturulan grafikler.

## 🛠️ Kurulum

Gerekli kütüphaneleri kurmak için:

```bash
pip install -r requirements.txt
```

## ▶️ Çalıştırma

Analizi başlatmak için terminalde şu komutu çalıştırın:

```bash
python main.py
```

Komut çalıştırıldığında:
1.  Veri setlerini yükler ve ön işlemden geçirir.
2.  Tüm özellikler için temel başarı (baseline) hesaplar.
3.  HBA algoritmasını 5, 10, 15 ve 20 özellik seçecek şekilde çalıştırır.
4.  Sonuçları terminale yazdırır.
5.  Başarı ve analiz grafiklerini (`.png` olarak) kaydeder.

## 📊 Örnek Sonuçlar

Yapılan analizlerde, **15-20 özellik** seçildiğinde **%96-97** civarında doğruluk oranlarına ulaşılmış ve tüm veri setini kullanmakla eşdeğer (bazı durumlarda daha iyi) performans elde edilmiştir.

Detaylı sonuçlar ve grafikler için `hba_results_walkthrough.md` dosyasını inceleyebilirsiniz.
