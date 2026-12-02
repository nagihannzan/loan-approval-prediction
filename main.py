import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
loan_applications = [
    {"application_id": "APP001", "age": 25, "monthly_income": 18000, "employment_status": "calisiyor", "marital_status": "bekar", "debt_to_income": 22, "credit_history": "orta", "guarantor": "yok", "loan_amount": 50000, "loan_term_months": 12, "approved": 1},
    {"application_id": "APP002", "age": 45, "monthly_income": 52000, "employment_status": "calisiyor", "marital_status": "evli", "debt_to_income": 18, "credit_history": "iyi", "guarantor": "yok", "loan_amount": 120000, "loan_term_months": 36, "approved": 1},
    {"application_id": "APP003", "age": 39, "monthly_income": 21000, "employment_status": "serbest", "marital_status": "evli", "debt_to_income": 47, "credit_history": "orta", "guarantor": "var", "loan_amount": 95000, "loan_term_months": 24, "approved": 0},
    {"application_id": "APP004", "age": 29, "monthly_income": 16000, "employment_status": "issiz", "marital_status": "bekar", "debt_to_income": 55, "credit_history": "kotu", "guarantor": "yok", "loan_amount": 40000, "loan_term_months": 18, "approved": 0},
    {"application_id": "APP005", "age": 33, "monthly_income": 30000, "employment_status": "calisiyor", "marital_status": "evli", "debt_to_income": 30, "credit_history": "iyi", "guarantor": "var", "loan_amount": 80000, "loan_term_months": 24, "approved": 1},
    {"application_id": "APP006", "age": 50, "monthly_income": 27000, "employment_status": "emekli", "marital_status": "evli", "debt_to_income": 35, "credit_history": "orta", "guarantor": "yok", "loan_amount": 60000, "loan_term_months": 12, "approved": 1},
    {"application_id": "APP007", "age": 41, "monthly_income": 19000, "employment_status": "calisiyor", "marital_status": "bosanmis", "debt_to_income": 49, "credit_history": "kotu", "guarantor": "var", "loan_amount": 70000, "loan_term_months": 24, "approved": 0},
    {"application_id": "APP008", "age": 37, "monthly_income": 44000, "employment_status": "serbest", "marital_status": "evli", "debt_to_income": 20, "credit_history": "iyi", "guarantor": "yok", "loan_amount": 110000, "loan_term_months": 36, "approved": 1},
    {"application_id": "APP009", "age": 31, "monthly_income": 15000, "employment_status": "calisiyor", "marital_status": "bekar", "debt_to_income": 52, "credit_history": "kotu", "guarantor": "yok", "loan_amount": 45000, "loan_term_months": 12, "approved": 0},
    {"application_id": "APP010", "age": 46, "monthly_income": 38000, "employment_status": "calisiyor", "marital_status": "evli", "debt_to_income": 26, "credit_history": "iyi", "guarantor": "var", "loan_amount": 100000, "loan_term_months": 24, "approved": 1},
    {"application_id": "APP011", "age": 28, "monthly_income": 22000, "employment_status": "serbest", "marital_status": "bekar", "debt_to_income": 33, "credit_history": "orta", "guarantor": "yok", "loan_amount": 65000, "loan_term_months": 18, "approved": 1},
    {"application_id": "APP012", "age": 52, "monthly_income": 14000, "employment_status": "emekli", "marital_status": "dul", "debt_to_income": 58, "credit_history": "kotu", "guarantor": "var", "loan_amount": 30000, "loan_term_months": 12, "approved": 0},
    {"application_id": "APP013", "age": 36, "monthly_income": 48000, "employment_status": "calisiyor", "marital_status": "evli", "debt_to_income": 19, "credit_history": "iyi", "guarantor": "yok", "loan_amount": 130000, "loan_term_months": 36, "approved": 1},
    {"application_id": "APP014", "age": 43, "monthly_income": 23000, "employment_status": "issiz", "marital_status": "evli", "debt_to_income": 61, "credit_history": "kotu", "guarantor": "var", "loan_amount": 50000, "loan_term_months": 24, "approved": 0},
    {"application_id": "APP015", "age": 34, "monthly_income": 26000, "employment_status": "calisiyor", "marital_status": "bekar", "debt_to_income": 29, "credit_history": "orta", "guarantor": "yok", "loan_amount": 72000, "loan_term_months": 24, "approved": 1},
    {"application_id": "APP016", "age": 40, "monthly_income": 32000, "employment_status": "serbest", "marital_status": "evli", "debt_to_income": 41, "credit_history": "orta", "guarantor": "var", "loan_amount": 85000, "loan_term_months": 24, "approved": 0},
    {"application_id": "APP017", "age": 27, "monthly_income": 17500, "employment_status": "calisiyor", "marital_status": "bekar", "debt_to_income": 24, "credit_history": "iyi", "guarantor": "yok", "loan_amount": 38000, "loan_term_months": 12, "approved": 1},
    {"application_id": "APP018", "age": 48, "monthly_income": 29000, "employment_status": "emekli", "marital_status": "evli", "debt_to_income": 39, "credit_history": "orta", "guarantor": "var", "loan_amount": 55000, "loan_term_months": 18, "approved": 1},
    {"application_id": "APP019", "age": 30, "monthly_income": 13000, "employment_status": "issiz", "marital_status": "bekar", "debt_to_income": 63, "credit_history": "kotu", "guarantor": "yok", "loan_amount": 25000, "loan_term_months": 12, "approved": 0},
    {"application_id": "APP020", "age": 38, "monthly_income": 41000, "employment_status": "calisiyor", "marital_status": "evli", "debt_to_income": 21, "credit_history": "iyi", "guarantor": "var", "loan_amount": 105000, "loan_term_months": 36, "approved": 1}
]
new_application = {
    "age": 35,
    "monthly_income": 34000,
    "employment_status": "calisiyor",
    "marital_status": "evli",
    "debt_to_income": 27,
    "credit_history": "iyi",
    "guarantor": "yok",
    "loan_amount": 85000,
    "loan_term_months": 24
}

df = pd.DataFrame(loan_applications)
new_df = pd.DataFrame([new_application])
def yeni_veri_kontrol(new_df):

    hatalar = []

    if not (0 < new_df["age"].iloc[0] < 100):
        hatalar.append("Yaş 0 ile 100 arasında olmalıdır.")

    if new_df["monthly_income"].iloc[0] <= 0:
        hatalar.append("Aylık gelir 0'dan büyük olmalıdır.")

    if not (0 < new_df["debt_to_income"].iloc[0] <= 100):
        hatalar.append("Borç/gelir oranı 0-100 arasında olmalıdır.")

    if new_df["loan_amount"].iloc[0] <= 0:
        hatalar.append("Kredi tutarı 0'dan büyük olmalıdır.")

    if new_df["loan_term_months"].iloc[0] <= 0:
        hatalar.append("Kredi vadesi 0'dan büyük olmalıdır.")

    if new_df["marital_status"].iloc[0] not in [
        "evli", "bekar", "dul", "bosanmis"
    ]:
        hatalar.append("Geçersiz medeni durum.")

    if new_df["employment_status"].iloc[0] not in [
        "calisiyor", "serbest", "issiz", "emekli"
    ]:
        hatalar.append("Geçersiz çalışma durumu.")

    if new_df["credit_history"].iloc[0] not in [
        "iyi", "orta", "kotu"
    ]:
        hatalar.append("Geçersiz kredi geçmişi.")

    if new_df["guarantor"].iloc[0] not in ["var", "yok"]:
        hatalar.append("Geçersiz kefil bilgisi.")

    if hatalar:
        for hata in hatalar:
            print(hata)
        return False

    print("Yeni başvuru verileri geçerli.")
    return True
def veri_dogrula_temizle(df):
    df.info()
    print("Veriler kontrol ediliyor...")
    invalid_ages = df[~((df["age"] > 0) & (df["age"] < 100))]
    if not invalid_ages.empty:
        print("Geçersiz yaş değeri olan satırlar:")
        print(invalid_ages)
        df = df.drop(invalid_ages.index)
    else:
        print("Tüm yaş değerleri geçerli.")
    invalid_monthly_income = df[~(df["monthly_income"] > 0)]
    if not invalid_monthly_income.empty:
        print("Geçersiz aylık gelir değeri olan satırlar:")
        print(invalid_monthly_income)
        df = df.drop(invalid_monthly_income.index)
    else:
        print("Tüm aylık gelir değerleri geçerli.")
    invalid_debt = df[~(df["debt_to_income"] > 0)]
    if not invalid_debt.empty:
        print("Geçersiz borç/gelir oranı olan satırlar:")
        print(invalid_debt)
        df = df.drop(invalid_debt.index)
    else:
        print("Tüm borç/gelir oranı değerleri geçerli.")
    invalid_loan_amount = df[~(df["loan_amount"] > 0)]
    if not invalid_loan_amount.empty:
        print("Geçersiz kredi tutarı değeri olan satırlar:")
        print(invalid_loan_amount)
        df = df.drop(invalid_loan_amount.index)
    else:
        print("Tüm kredi tutarı değerleri geçerli.")
    invalid_loan_term_months = df[~(df["loan_term_months"] > 0)]
    if not invalid_loan_term_months.empty:
        print("Geçersiz vade süresi değeri olan satırlar:")
        print(invalid_loan_term_months)
        df = df.drop(invalid_loan_term_months.index)
    else:
        print("Tüm vade süresi değerleri geçerli.")
    invalid_approved = df[~(df["approved"].isin([0, 1]))]
    if not invalid_approved.empty:
        print("Geçersiz onay değeri olan satırlar:")
        print(invalid_approved)
        df = df.drop(invalid_approved.index)
    else:
        print("Tüm onay değerleri geçerli.")
    invalid_marital_status = df[~df["marital_status"].isin(["evli", "bekar", "dul", "bosanmis"])]
    if not invalid_marital_status.empty:
        print("Geçersiz medeni durum değeri olan satırlar:")
        print(invalid_marital_status)
        df = df.drop(invalid_marital_status.index)
    else:
        print("Tüm medeni durum değerleri geçerli.")
    invalid_employment_status = df[~df["employment_status"].isin(["calisiyor", "serbest", "issiz", "emekli"])]
    if not invalid_employment_status.empty:
        print("Geçersiz çalışma durumu değeri olan satırlar:")
        print(invalid_employment_status)
        df = df.drop(invalid_employment_status.index)
    else:
        print("Tüm çalışma durumu değerleri geçerli.")
    invalid_credit_history = df[~df["credit_history"].isin(["iyi", "orta", "kotu"])]
    if not invalid_credit_history.empty:
        print("Geçersiz kredi geçmişi değeri olan satırlar:")
        print(invalid_credit_history)
        df = df.drop(invalid_credit_history.index)
    else:
        print("Tüm kredi geçmişi değerleri geçerli.")
    invalid_guarantor = df[~df["guarantor"].isin(["var", "yok"])]
    if not invalid_guarantor.empty:
        print("Geçersiz kefil değeri olan satırlar:")
        print(invalid_guarantor)
        df = df.drop(invalid_guarantor.index)
    else:
        print("Tüm kefil değerleri geçerli.")
    print("Temizlenmiş Veri Seti:")
    temizlenen = len(loan_applications) - len(df)
    print(f"Silinen Kayıt Sayısı: {temizlenen}")
    return df

sayisal = df.drop(columns=[
    "employment_status", "marital_status",
    "credit_history", "guarantor", "application_id", "approved"
]).columns.tolist()

kategorik = [
    "employment_status", "marital_status",
    "credit_history", "guarantor"
]

def veri_isle(df):
    onisleme = ColumnTransformer([
        ("sayisal", Pipeline([
            ("doldur", SimpleImputer(strategy = "median")),
            ("olcek", StandardScaler()),
        ]),sayisal),
        ("kategorik", Pipeline([
            ("doldur", SimpleImputer(strategy = "most_frequent")),
            ("kodla", OneHotEncoder(handle_unknown = "ignore")),
        ]),kategorik)
    ])
    modeller = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=5, random_state=42)
    }
    pipeline_listesi = {}
    for isim, model in modeller.items():
        pipeline_listesi[isim] = Pipeline([
            ("onisleme", onisleme),
            ("model", model)
        ])
    return pipeline_listesi

X = df.drop(["application_id", "approved"], axis=1)
y = df["approved"]

def veri_ayir(df, X, y):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size = 0.25, random_state = 42)
    return  X_tr, X_te, y_tr, y_te

def egitim(pipeline_listesi, X_tr, y_tr):
    for isim, model in pipeline_listesi.items():
        model.fit(X_tr, y_tr)
        print(f"{isim} eğitildi.")


def tahmin_uret(pipeline_listesi, X_te):
    tahminler = {}
    accuracy_scores = {}
    matriksler = {}
    for isim, model in pipeline_listesi.items():
        tahmin = model.predict(X_te)
        accuracy = accuracy_score(y_te, tahmin)
        conf_matrix = confusion_matrix(y_te, tahmin)
        matriksler[isim] = conf_matrix
        tahminler[isim] = tahmin
        accuracy_scores[isim] = accuracy
        print(f"{isim} tahminleri: {tahmin}")
        print(f"{isim} accuracy score: {accuracy:.2f}")
        print(f"{isim} confusion matrix: {conf_matrix}")
    return tahminler, accuracy_scores, matriksler

def yeni_basvuru_tahmin(pipeline_listesi, new_df):
    if not yeni_veri_kontrol(new_df):
        print("Tahmin üretilemedi. Verileri kontrol ediniz.")
        return
    for isim, model in pipeline_listesi.items():
        tahmin = model.predict(new_df)
        sonuc = "Onaylandı" if tahmin[0] == 1 else "Reddedildi"
        print(f"{isim}: {sonuc}")
def rapor(accuracy_scores):
    en_yuksek = max(accuracy_scores.values())
    en_iyi_modeller = [
        isim for isim, skor in accuracy_scores.items()
        if skor == en_yuksek
    ]
    print(f"En yüksek skor: {en_yuksek}")
    if len(en_iyi_modeller) > 1:
        for isim in en_iyi_modeller:
            print(isim)
    else:
        print(f"En başarılı model: {en_iyi_modeller[0]}")


def degerlendirme(df, accuracy_scores):
    print("\n========== VERİ SETİ DEĞERLENDİRMESİ ==========")
    print("\n1. KREDİ ONAYINI ETKİLEYEBİLECEK ÖZELLİKLER")
    for sutun in ["credit_history", "employment_status", "guarantor"]:
        oranlar = df.groupby(sutun)["approved"].mean() * 100
        print(f"\n{sutun} bazında onay oranları:")
        for kategori, oran in oranlar.items():
            print(f"{kategori}: %{oran:.2f}")

    print("\n2. BORÇ / GELİR ORANI ANALİZİ")
    esik = df["debt_to_income"].median()
    dusuk_borc = df[df["debt_to_income"] <= esik]
    yuksek_borc = df[df["debt_to_income"] > esik]
    dusuk_red = (1 - dusuk_borc["approved"].mean()) * 100
    yuksek_red = (1 - yuksek_borc["approved"].mean()) * 100
    print(f"Medyan borç/gelir oranı: {esik:.2f}")
    print(f"Daha düşük borç oranında red: %{dusuk_red:.2f}")
    print(f"Daha yüksek borç oranında red: %{yuksek_red:.2f}")

    if yuksek_red > dusuk_red:
        print("Yorum: Borç/gelir oranı yükseldikçe red eğilimi artıyor.")
    elif yuksek_red < dusuk_red:
        print("Yorum: Yüksek borç/gelir grubunda red oranı daha düşük.")
    else:
        print("Yorum: İki grupta red oranları eşit.")

    print("\n3. KREDİ GEÇMİŞİ ANALİZİ")
    kredi_oranlari = df.groupby("credit_history")["approved"].mean() * 100
    iyi_oran = kredi_oranlari.get("iyi", 0)
    kotu_oran = kredi_oranlari.get("kotu", 0)
    print(f"İyi kredi geçmişi onay oranı: %{iyi_oran:.2f}")
    print(f"Kötü kredi geçmişi onay oranı: %{kotu_oran:.2f}")

    if iyi_oran > kotu_oran:
        print("Yorum: İyi kredi geçmişine sahip bireylerde onay oranı daha yüksek.")
    elif iyi_oran < kotu_oran:
        print("Yorum: Kötü kredi geçmişine sahip bireylerde onay oranı daha yüksek.")
    else:
        print("Yorum: İki grubun onay oranı eşit.")

    print("\n4. KEFİL ANALİZİ")
    riskli_basvurular = df[
        (df["debt_to_income"] > esik) |
        (df["credit_history"] == "kotu")
    ]
    kefil_oranlari = riskli_basvurular.groupby("guarantor")["approved"].mean() * 100
    kefilli = kefil_oranlari.get("var", None)
    kefilsiz = kefil_oranlari.get("yok", None)
    print(f"Riskli kefilli başvurularda onay: "
          f"%{kefilli:.2f}" if kefilli is not None else "Riskli kefilli başvuru yok.")
    print(f"Riskli kefilsiz başvurularda onay: "
          f"%{kefilsiz:.2f}" if kefilsiz is not None else "Riskli kefilsiz başvuru yok.")

    if kefilli is not None and kefilsiz is not None:
        if kefilli > kefilsiz:
            print("Yorum: Riskli başvurularda kefil varlığı daha yüksek onay oranıyla ilişkili.")
        elif kefilli < kefilsiz:
            print("Yorum: Riskli başvurularda kefilli grubun onay oranı daha düşük.")
        else:
            print("Yorum: Kefilli ve kefilsiz grupların onay oranı eşit.")

    print("\n5. MODEL PERFORMANS KARŞILAŞTIRMASI")
    for isim, skor in accuracy_scores.items():
        print(f"{isim}: %{skor * 100:.2f}")
    if accuracy_scores:
        en_yuksek = max(accuracy_scores.values())
        en_dusuk = min(accuracy_scores.values())
        fark = en_yuksek - en_dusuk

        print(f"\nModeller arasındaki accuracy farkı: %{fark * 100:.2f}")
        if fark <= 0.05:
            print("Yorum: Modellerin performansları birbirine oldukça yakın.")
        else:
            print("Yorum: Modeller arasında belirgin performans farkı bulunuyor.")
        en_iyi = [
            isim for isim, skor in accuracy_scores.items()
            if skor == en_yuksek
        ]
        print("En yüksek skora sahip model(ler):", ", ".join(en_iyi))

    print("\n========== DEĞERLENDİRME TAMAMLANDI ==========")



df = veri_dogrula_temizle(df)
print(df)
pipeline_listesi = veri_isle(df)
X_tr, X_te, y_tr, y_te = veri_ayir(df, X, y)
egitim(pipeline_listesi, X_tr, y_tr)
tahminler, accuracy_scores, matriksler = tahmin_uret(pipeline_listesi, X_te)
rapor(accuracy_scores)
yeni_basvuru_tahmin(pipeline_listesi, new_df)
degerlendirme(df, accuracy_scores)




