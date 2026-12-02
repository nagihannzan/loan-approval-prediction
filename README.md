# 💳 Kredi Başvurusu Onay Tahmini ve Model Karşılaştırması

## 📌 Proje Hakkında

Bu proje, kredi başvurularının onaylanma durumunu tahmin etmek amacıyla geliştirilmiş bir makine öğrenmesi uygulamasıdır.

Python ve Scikit-learn kullanılarak farklı sınıflandırma algoritmaları uygulanmış, modellerin performansları karşılaştırılmış ve kredi onay kararlarıyla ilişkili olabilecek değişkenler analiz edilmiştir.

Proje kapsamında ayrıca yeni kredi başvurularının doğrulanması ve eğitilmiş modeller aracılığıyla tahmin edilmesi sağlanmıştır.

## 🎯 Projenin Amacı

- Kredi başvuru verilerini analiz etmek.
- Veri doğrulama ve temizleme işlemlerini gerçekleştirmek.
- Farklı makine öğrenmesi algoritmalarını uygulamak.
- Modellerin tahmin performanslarını karşılaştırmak.
- Kredi onayını etkileyebilecek değişkenleri incelemek.
- Yeni kredi başvuruları için tahmin üretmek.

## 🛠️ Kullanılan Teknolojiler

| Teknoloji / Kütüphane | Kullanım Amacı |
|---|---|
| Python | Proje geliştirme dili |
| Pandas | Veri analizi ve manipülasyonu |
| NumPy | Sayısal işlemler |
| Scikit-learn | Makine öğrenmesi ve modelleme |

## 🤖 Kullanılan Makine Öğrenmesi Modelleri

Projede üç farklı sınıflandırma algoritması kullanılmıştır:

- **Logistic Regression:** İkili sınıflandırma işlemi.
- **Decision Tree Classifier:** Karar ağacı tabanlı sınıflandırma.
- **Random Forest Classifier:** Birden fazla karar ağacının birlikte kullanıldığı sınıflandırma yöntemi.

## ⚙️ Proje Aşamaları

1. **Veri Setinin Oluşturulması:** Kredi başvurularına ait örnek verilerin hazırlanması.
2. **Veri Doğrulama ve Temizleme:** Geçersiz verilerin kontrol edilmesi ve veri setinden çıkarılması.
3. **Veri Ön İşleme:**
   - Eksik değerlerin `SimpleImputer` ile doldurulması.
   - Sayısal değişkenlerin `StandardScaler` ile ölçeklendirilmesi.
   - Kategorik değişkenlerin `OneHotEncoder` ile dönüştürülmesi.
4. **Veri Setinin Bölünmesi:** `train_test_split` kullanılarak eğitim ve test verilerinin ayrılması.
5. **Pipeline Oluşturulması:** Ön işleme ve sınıflandırma adımlarının birleştirilmesi.
6. **Model Eğitimi:** Üç farklı sınıflandırma algoritmasının eğitilmesi.
7. **Model Karşılaştırması:** Accuracy Score metriği kullanılarak modellerin performanslarının değerlendirilmesi.
8. **Veri Analizi ve Yorumlama:** Kredi geçmişi, borç/gelir oranı ve kefil gibi değişkenlerin onay oranlarıyla ilişkilerinin incelenmesi.
9. **Yeni Başvuru Tahmini:** Yeni kredi başvurularının doğrulanması ve eğitilmiş modellerle tahmin üretilmesi.

## 📊 İncelenen Değişkenler

| Değişken | Açıklama |
|---|---|
| age | Başvuru sahibinin yaşı |
| monthly_income | Aylık gelir |
| employment_status | Çalışma durumu |
| marital_status | Medeni durum |
| debt_to_income | Borç / gelir oranı |
| credit_history | Kredi geçmişi |
| guarantor | Kefil durumu |
| loan_amount | Talep edilen kredi tutarı |
| loan_term_months | Kredi vadesi |
| approved | Kredi onay durumu (hedef değişken) |

## 📈 Model Değerlendirme

Modellerin performansları Accuracy Score metriği üzerinden karşılaştırılmaktadır.

Ayrıca veri setindeki değişkenler üzerinden aşağıdaki sorular incelenmektedir:

- Borç/gelir oranı yükseldikçe kredi reddi artıyor mu?
- Kredi geçmişi iyi olan bireylerin onay oranı daha yüksek mi?
- Kefil varlığı riskli başvurularda onay oranıyla ilişkili mi?
- Modellerin performansları arasında ne kadar fark bulunuyor?

## 📂 Proje Yapısı

```text
loan-approval-prediction/
│
├── main.py
├── README.md
└── requirements.txt
```

## 🚀 Kurulum ve Çalıştırma

Projeyi bilgisayarınıza klonlayın:

```bash
git clone https://github.com/kullanici-adi/loan-approval-prediction.git
```

Proje dizinine gidin:

```bash
cd loan-approval-prediction
```

Gerekli kütüphaneleri yükleyin:

```bash
pip install -r requirements.txt
```

Projeyi çalıştırın:

```bash
python main.py
```

## 📚 Kazanımlar

Bu proje geliştirilirken aşağıdaki konularda uygulamalı deneyim kazanılması hedeflenmiştir:

- Python ile veri analizi
- Pandas ve NumPy kullanımı
- Veri temizleme ve doğrulama
- Makine öğrenmesi algoritmaları
- Veri ön işleme teknikleri
- Scikit-learn Pipeline kullanımı
- Model eğitimi ve tahmin
- Model performanslarının karşılaştırılması
- Veri analizi sonuçlarının yorumlanması

## ⚠️ Not

Bu proje eğitim ve uygulama amacıyla hazırlanmış, örnek veriler kullanan bir çalışmadır. Gerçek kredi değerlendirme süreçlerinde kullanılmak üzere tasarlanmamıştır.

---

**Geliştirme Amacı:** Veri bilimi ve makine öğrenmesi alanındaki teorik bilgileri uygulamalı bir projeye dönüştürmek.
