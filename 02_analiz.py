# -*- coding: utf-8 -*-
# =====================================================================
# 02_analiz.py
# Proje: Dijital Oyunlar ve Bilişsel Performans (Osman ve ark., 2023)
# Amaç : Ham veriden ana örneklemi oluşturmak, EDA, ekonometrik analiz
#        (OLS, HC3 sağlam standart hata) ve destekleyici makine öğrenmesi.
# Çalıştırma: IDLE'de bu dosyayı aç, F5 (Run Module).
# Not  : Ham dosya (osman.csv) sadece OKUNUR, değiştirilmez.
#        Sonuçlar gözlemsel ilişkidir; nedensellik iddiası yoktur.
# =====================================================================

import os
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # grafikleri ekrana açmadan dosyaya kaydet (IDLE donmasın)
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SEED = 20261213
BASE = Path(os.environ.get("OSMAN_BASE", Path(__file__).resolve().parent))
RAW = BASE / "data" / "raw" / "osman.csv"
PROC = BASE / "data" / "processed"
OUT = BASE / "outputs"
FIG = OUT / "figures"
for p in (PROC, OUT, FIG):
    p.mkdir(parents=True, exist_ok=True)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

SKILLS = ["AR", "DSC", "FVMS", "RVMS", "TMA", "TMB", "GR", "PM"]


def baslik(metin):
    print("\n" + "=" * 70)
    print(metin)
    print("=" * 70)


# ---------------------------------------------------------------------
# 1) VERİYİ OKU ve TEMEL KONTROLLER
# ---------------------------------------------------------------------
baslik("1) VERI OKUMA ve KONTROLLER")
df_raw = pd.read_csv(RAW)
print("Ham veri boyutu:", df_raw.shape, "(beklenen: (213569, 19))")
print("user_id tekil mi:", df_raw["user_id"].is_unique)
fark = (df_raw["GI2"] - df_raw["GI1"] - df_raw["GI_change"]).abs().max()
print("max |GI2 - GI1 - GI_change|:", fark, "(beklenen ~0)")
print("Yas araligi:", df_raw["age"].min(), "-", df_raw["age"].max())

# ---------------------------------------------------------------------
# 2) AYKIRI DEĞER İNCELEMESİ (silmiyoruz, sadece raporluyoruz)
# ---------------------------------------------------------------------
baslik("2) AYKIRI DEGER INCELEMESI")
q = [0.5, 0.9, 0.99, 0.999, 1.0]
print("Oyun sayilarinin yuzdelikleri:")
print(df_raw[["games_preT1", "games_T1T2"]].quantile(q).round(1))
print("\nGI_change yuzdelikleri:")
print(df_raw["GI_change"].quantile([0.001, 0.01, 0.5, 0.99, 0.999]).round(2))
print("|GI_change| > 30 olan kisi sayisi:", int((df_raw["GI_change"].abs() > 30).sum()))
print("games_T1T2 == 0 olan kisi sayisi:", int((df_raw["games_T1T2"] == 0).sum()))

# ---------------------------------------------------------------------
# 3) ANA ÖRNEKLEM ve DEĞİŞKEN HAZIRLIĞI
# ---------------------------------------------------------------------
baslik("3) ANA ORNEKLEM (games_preT1 <= 25)")
df = df_raw[df_raw["games_preT1"] <= 25].copy()
print("Ana orneklem boyutu:", df.shape, "(beklenen: 107005 satir)")

# Eksik cinsiyet/eğitim -> ayrı kategori (satır silmiyoruz)
df["gender_c"] = df["gender"].fillna("bilinmiyor").astype(str)
df["edu_c"] = df["education"].map(lambda v: "bilinmiyor" if pd.isna(v) else str(int(v)))
# Çarpık oyun sayıları için log2(1 + x) dönüşümü
df["log2_games"] = np.log2(1 + df["games_T1T2"])
df["log2_pre"] = np.log2(1 + df["games_preT1"])

print(df[["age", "GI1", "GI2", "GI_change", "games_T1T2", "log2_games"]].describe().T.round(2))
df.to_csv(PROC / "analiz_ana_orneklem.csv", index=False)
print("Kaydedildi:", PROC / "analiz_ana_orneklem.csv")

# ---------------------------------------------------------------------
# 4) KEŞİFSEL VERİ ANALİZİ (EDA)
# ---------------------------------------------------------------------
baslik("4) EDA: oyun sayisi gruplarina gore ortalama GI_change")
df["oyun_grubu"] = pd.qcut(df["games_T1T2"], 5, duplicates="drop")
eda_ham = df.groupby("oyun_grubu", observed=True)["GI_change"].agg(["count", "mean", "std"])
eda = eda_ham.round(3)
print(eda)
eda.to_csv(OUT / "eda_oyun_grubu.csv")


def tr_sayi(x, basamak=0):
    """Sayıyı Türkçe biçimde yazar: binlik nokta, ondalık virgül.
    Yuvarlama yarımı yukarı yapılır (2,025 -> 2,03)."""
    yuvarlak = Decimal(str(x)).quantize(Decimal(1).scaleb(-basamak), rounding=ROUND_HALF_UP)
    metin = f"{yuvarlak:,.{basamak}f}"
    return metin.replace(",", "#").replace(".", ",").replace("#", ".")


def oyun_grubu_grafigi(eda, dosya):
    """README'deki beş oyun grubu grafiği (sonuclar/oyun_gruplari.png).
    Oyun sayıları tam sayı olduğundan (a, b] aralığı a+1–b olarak yazılır."""
    araliklar = list(eda.index)
    etiketler = []
    for k, aralik in enumerate(araliklar):
        alt = 0 if k == 0 else int(aralik.left) + 1
        if k == len(araliklar) - 1:
            metin = f"{alt} ve üzeri"
        else:
            metin = f"{alt}–{int(aralik.right)}"
        etiketler.append(metin + "\n" + tr_sayi(eda["count"].iloc[k]) + " kişi")
    renkler = ["#365B70"] * (len(eda) - 1) + ["#00695C"]
    fig, ax = plt.subplots(figsize=(9.8, 3.4))
    cubuk = ax.bar(range(len(eda)), eda["mean"], width=0.6, color=renkler, zorder=2)
    for c, deger in zip(cubuk, eda["mean"]):
        ax.text(c.get_x() + c.get_width() / 2, deger + 0.08, tr_sayi(deger, 2),
                ha="center", va="bottom", fontsize=13, fontweight="bold", color="#1B2F3E")
    ax.set_xticks(range(len(eda)), etiketler, fontsize=11)
    ax.set_xlabel("İki test arasında oynanan oyun sayısı (beş eşit büyüklükte grup)", fontsize=11)
    ax.set_ylabel("Ortalama puan değişimi\n(ikinci test − ilk test)", fontsize=11)
    ax.set_ylim(0, max(5, float(eda["mean"].max()) + 0.8))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: tr_sayi(v)))
    ax.grid(axis="y", color="#DDE3E6", zorder=0)
    for kenar in ("top", "right", "left"):
        ax.spines[kenar].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(dosya, dpi=200)
    plt.close(fig)


oyun_grubu_grafigi(eda_ham, FIG / "oyun_gruplari.png")  # yuvarlanmamış ortalamalar

print("\nKorelasyonlar (Pearson):")
kor = df[["GI_change", "log2_games", "games_T1T2", "GI1", "age", "log2_pre"]].corr().round(3)
print(kor)
kor.to_csv(OUT / "korelasyon.csv")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].hist(df["games_T1T2"], bins=100)
ax[0].set_title("games_T1T2 (ham)")
ax[1].hist(df["log2_games"], bins=50)
ax[1].set_title("log2(1 + games_T1T2)")
fig.tight_layout()
fig.savefig(FIG / "oyun_dagilimi.png", dpi=120)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 4))
eda["mean"].plot(kind="bar", ax=ax)
ax.set_ylabel("Ortalama GI_change")
ax.set_title("Oyun sayisi (5 dilim) ve GI degisimi")
fig.tight_layout()
fig.savefig(FIG / "oyun_grubu_gi_change.png", dpi=120)
plt.close(fig)

# ---------------------------------------------------------------------
# 5) EKONOMETRİK ANALİZ: OLS + HC3
# ---------------------------------------------------------------------
baslik("5) OLS (HC3): GI_change ~ log2_games + kontroller")
KONTROL = "age + C(gender_c) + C(edu_c) + GI1 + log2_pre"
m0 = smf.ols("GI_change ~ log2_games", data=df).fit(cov_type="HC3")
m1 = smf.ols("GI_change ~ log2_games + " + KONTROL, data=df).fit(cov_type="HC3")
print("Model 0 (kontrolsuz)  log2_games katsayisi: %.4f  (SE %.4f)  R2=%.4f"
      % (m0.params["log2_games"], m0.bse["log2_games"], m0.rsquared))
print(m1.summary())

# Çoklu doğrusallık (VIF) - sayısal değişkenler
X_vif = df[["log2_games", "age", "GI1", "log2_pre"]].assign(sabit=1.0)
vif = pd.Series([variance_inflation_factor(X_vif.values, i) for i in range(X_vif.shape[1] - 1)],
                index=X_vif.columns[:-1]).round(2)
print("\nVIF:\n", vif)

# Kalıntı grafiği
fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(m1.fittedvalues, m1.resid, s=2, alpha=0.2)
ax.axhline(0, color="red")
ax.set_xlabel("Tahmin")
ax.set_ylabel("Kalinti")
ax.set_title("Model 1 kalintilari")
fig.tight_layout()
fig.savefig(FIG / "ols_kalinti.png", dpi=120)
plt.close(fig)

# Sağlamlık 1: tüm örneklem (games_preT1 kontrol edilerek)
df_all = df_raw.copy()
df_all["gender_c"] = df_all["gender"].fillna("bilinmiyor").astype(str)
df_all["edu_c"] = df_all["education"].map(lambda v: "bilinmiyor" if pd.isna(v) else str(int(v)))
df_all["log2_games"] = np.log2(1 + df_all["games_T1T2"])
df_all["log2_pre"] = np.log2(1 + df_all["games_preT1"])
m_all = smf.ols("GI_change ~ log2_games + " + KONTROL, data=df_all).fit(cov_type="HC3")
# Sağlamlık 2: GI_change uçları (%0.5 - %99.5) dışarıda
alt, ust = df["GI_change"].quantile([0.005, 0.995])
m_trim = smf.ols("GI_change ~ log2_games + " + KONTROL,
                 data=df[df["GI_change"].between(alt, ust)]).fit(cov_type="HC3")

saglam = pd.DataFrame({
    "model": ["M0 kontrolsuz", "M1 ana", "Tum orneklem", "Uclar kirpilmis"],
    "n": [int(m0.nobs), int(m1.nobs), int(m_all.nobs), int(m_trim.nobs)],
    "beta_log2_games": [m.params["log2_games"] for m in (m0, m1, m_all, m_trim)],
    "se_HC3": [m.bse["log2_games"] for m in (m0, m1, m_all, m_trim)],
    "p": [m.pvalues["log2_games"] for m in (m0, m1, m_all, m_trim)],
    "R2": [m.rsquared for m in (m0, m1, m_all, m_trim)],
}).round(4)
print("\nSaglamlik ozet tablosu:")
print(saglam)
saglam.to_csv(OUT / "ols_saglamlik.csv", index=False)

# ---------------------------------------------------------------------
# 6) 8 BİLİŞSEL BECERİ İÇİN AYRI MODELLER
# ---------------------------------------------------------------------
baslik("6) BECERI BAZINDA OLS (HC3)")
satirlar = []
for s in SKILLS:
    y = "change_nrm_" + s
    m = smf.ols(y + " ~ log2_games + " + KONTROL, data=df).fit(cov_type="HC3")
    satirlar.append({"beceri": s, "n": int(m.nobs), "beta": m.params["log2_games"],
                     "se_HC3": m.bse["log2_games"], "p": m.pvalues["log2_games"],
                     "R2": m.rsquared})
beceri = pd.DataFrame(satirlar)
beceri["p_bonferroni"] = (beceri["p"] * len(SKILLS)).clip(upper=1)
beceri = beceri.round(4)
print(beceri)
beceri.to_csv(OUT / "ols_beceriler.csv", index=False)

fig, ax = plt.subplots(figsize=(7, 4))
ax.errorbar(beceri["beceri"], beceri["beta"], yerr=1.96 * beceri["se_HC3"], fmt="o")
ax.axhline(0, color="grey")
ax.set_ylabel("log2_games katsayisi (%95 GA)")
ax.set_title("Beceri bazinda oyun sayisi etkisi (iliski)")
fig.tight_layout()
fig.savefig(FIG / "beceri_katsayilari.png", dpi=120)
plt.close(fig)

# ---------------------------------------------------------------------
# 7) MAKİNE ÖĞRENMESİ: GI2 tahmini, games_T1T2 VAR vs YOK
# ---------------------------------------------------------------------
baslik("7) ML: GI2 tahmini (oyun sayisi ile / olmadan)")
SAYISAL_TEMEL = ["age", "GI1", "log2_pre"]
KATEGORIK = ["gender_c", "edu_c"]
train, test = train_test_split(df, test_size=0.2, random_state=SEED)
print("Egitim:", len(train), " Test:", len(test))


def model_kur(ad, sayisal):
    on_isleme = ColumnTransformer([
        ("num", StandardScaler(), sayisal),
        ("cat", OneHotEncoder(handle_unknown="ignore"), KATEGORIK),
    ])
    if ad == "Baseline(ortalama)":
        reg = DummyRegressor()
    elif ad == "Ridge":
        reg = Ridge(alpha=1.0)
    elif ad == "RandomForest":
        reg = RandomForestRegressor(n_estimators=100, min_samples_leaf=20,
                                    n_jobs=-1, random_state=SEED)
    else:
        reg = HistGradientBoostingRegressor(random_state=SEED)
    return Pipeline([("prep", on_isleme), ("model", reg)])


sonuc = []
for set_adi, sayisal in [("oyun YOK", SAYISAL_TEMEL),
                         ("oyun VAR", SAYISAL_TEMEL + ["log2_games"])]:
    for ad in ["Baseline(ortalama)", "Ridge", "RandomForest", "HistGradBoost"]:
        pipe = model_kur(ad, sayisal)
        pipe.fit(train[sayisal + KATEGORIK], train["GI2"])
        tahmin = pipe.predict(test[sayisal + KATEGORIK])
        sonuc.append({"ozellik_seti": set_adi, "model": ad,
                      "MAE": mean_absolute_error(test["GI2"], tahmin),
                      "RMSE": mean_squared_error(test["GI2"], tahmin) ** 0.5,
                      "R2": r2_score(test["GI2"], tahmin)})
        print("  bitti:", set_adi, ad)
ml = pd.DataFrame(sonuc).round(4)
print(ml)
ml.to_csv(OUT / "ml_sonuclar.csv", index=False)

fark_tablo = ml.pivot(index="model", columns="ozellik_seti", values="R2")
fark_tablo["R2_artisi"] = fark_tablo["oyun VAR"] - fark_tablo["oyun YOK"]
print("\nOyun sayisinin eklenmesiyle test R2 artisi:")
print(fark_tablo.round(4))

baslik("BITTI. Tablolar: " + str(OUT) + "  Grafikler: " + str(FIG))
