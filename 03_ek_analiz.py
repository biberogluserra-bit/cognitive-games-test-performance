# -*- coding: utf-8 -*-
# =====================================================================
# 03_ek_analiz.py
# Amaç: 02_analiz.py sonuçlarının sağlamlık / savunma kontrolleri
#   A) Fonksiyon biçimi (log2 doğru mu? kukla, kare terim, spline)
#   B) Etki büyüklüğü (somut oyun sayılarında tahmin farkı, SD cinsinden)
#   C) Etkileşimler (yaş, GI1) ve yaş grubu bazında katsayılar
#   D) Duyarlılık (0 oyun çıkarılmış, age_group, cinsiyet referansı "f")
#   E) ML: 5 katlı çapraz doğrulama + bootstrap güven aralığı
# Çalıştırma: IDLE'de aç, F5. Ham veri sadece okunur.
# =====================================================================

import os
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.model_selection import KFold, train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score

SEED = 20261213
BASE = Path(os.environ.get("OSMAN_BASE", Path(__file__).resolve().parent))
RAW = BASE / "data" / "raw" / "osman.csv"
OUT = BASE / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def baslik(metin):
    print("\n" + "=" * 70)
    print(metin)
    print("=" * 70)


# --- Veri hazırlığı (02_analiz.py ile aynı) ---
df_raw = pd.read_csv(RAW)
df = df_raw[df_raw["games_preT1"] <= 25].copy()
df["gender_c"] = df["gender"].fillna("bilinmiyor").astype(str)
df["edu_c"] = df["education"].map(lambda v: "bilinmiyor" if pd.isna(v) else str(int(v)))
df["log2_games"] = np.log2(1 + df["games_T1T2"])
df["log2_pre"] = np.log2(1 + df["games_preT1"])
df["age_m"] = df["age"] - df["age"].mean()      # merkezlenmiş yaş
df["GI1_m"] = df["GI1"] - df["GI1"].mean()      # merkezlenmiş GI1
print("Ana orneklem:", df.shape)

# Cinsiyet referansı artık "f" (kadın, en kalabalık grup)
KONTROL = "age + C(gender_c, Treatment('f')) + C(edu_c) + GI1 + log2_pre"
ana = smf.ols("GI_change ~ log2_games + " + KONTROL, data=df).fit(cov_type="HC3")
print("Ana model (ref=f) log2_games beta: %.4f  SE %.4f  R2 %.4f"
      % (ana.params["log2_games"], ana.bse["log2_games"], ana.rsquared))
print("Cinsiyet katsayilari (ref=f):")
print(ana.params.filter(like="gender").round(4))

# ---------------------------------------------------------------------
# A) FONKSİYON BİÇİMİ
# ---------------------------------------------------------------------
baslik("A) FONKSIYON BICIMI")
df["oyun_q"] = pd.qcut(df["games_T1T2"], 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
m_lin = smf.ols("GI_change ~ games_T1T2 + " + KONTROL, data=df).fit(cov_type="HC3")
m_log = ana
m_kare = smf.ols("GI_change ~ log2_games + I(log2_games**2) + " + KONTROL, data=df).fit(cov_type="HC3")
m_kukla = smf.ols("GI_change ~ C(oyun_q) + " + KONTROL, data=df).fit(cov_type="HC3")
m_spline = smf.ols("GI_change ~ bs(log2_games, df=4) + " + KONTROL, data=df).fit(cov_type="HC3")
bicim = pd.DataFrame({
    "model": ["ham oyun (dogrusal)", "log2 (ana)", "log2 + kare", "5 dilim kukla", "spline(log2, df=4)"],
    "R2": [m.rsquared for m in (m_lin, m_log, m_kare, m_kukla, m_spline)],
    "AIC": [m.aic for m in (m_lin, m_log, m_kare, m_kukla, m_spline)],
    "BIC": [m.bic for m in (m_lin, m_log, m_kare, m_kukla, m_spline)],
}).round(2)
print(bicim)
print("\nKare terim katsayisi: %.4f  p=%.4g" % (m_kare.params["I(log2_games ** 2)"],
                                               m_kare.pvalues["I(log2_games ** 2)"]))
print("\nKukla model (Q1'e gore fark):")
print(m_kukla.params.filter(like="oyun_q").round(3))
print(m_kukla.bse.filter(like="oyun_q").round(3).rename("SE"))
print("Dilim sinirlari:", pd.qcut(df["games_T1T2"], 5).cat.categories.tolist())
bicim.to_csv(OUT / "ek_A_fonksiyon_bicimi.csv", index=False)

# ---------------------------------------------------------------------
# B) ETKİ BÜYÜKLÜĞÜ
# ---------------------------------------------------------------------
baslik("B) ETKI BUYUKLUGU (diger degiskenler sabitken)")
b = ana.params["log2_games"]
sd_gi1 = df["GI1"].std()
sd_chg = df["GI_change"].std()
satir = []
for a, c in [(50, 100), (100, 200), (100, 400), (104, 353), (50, 1000)]:
    fark = b * (np.log2(1 + c) - np.log2(1 + a))
    satir.append({"oyun_a": a, "oyun_b": c, "GI_fark": fark,
                  "GI1_SD_cinsinden": fark / sd_gi1, "GIchange_SD_cinsinden": fark / sd_chg})
etki = pd.DataFrame(satir).round(3)
print(etki)
print("(104 ve 353 = oyun sayisinin 25. ve 75. yuzdelikleri)")
std_beta = b * df["log2_games"].std() / sd_chg
print("Standardize beta (log2_games -> GI_change): %.3f" % std_beta)
etki.to_csv(OUT / "ek_B_etki_buyuklugu.csv", index=False)

# ---------------------------------------------------------------------
# C) ETKİLEŞİMLER
# ---------------------------------------------------------------------
baslik("C) ETKILESIMLER")
KONTROL_M = "age_m + C(gender_c, Treatment('f')) + C(edu_c) + GI1_m + log2_pre"
m_int = smf.ols("GI_change ~ log2_games * age_m + log2_games * GI1_m + " + KONTROL_M,
                data=df).fit(cov_type="HC3")
print(m_int.params[["log2_games", "log2_games:age_m", "log2_games:GI1_m"]].round(4))
print(m_int.pvalues[["log2_games", "log2_games:age_m", "log2_games:GI1_m"]].rename("p"))
print("Yorum: log2_games:age_m, yas 1 yil arttiginda oyun katsayisinin ne kadar degistigi.")

print("\nYas grubu bazinda log2_games katsayisi:")
grup = []
for g, alt in df.groupby("age_group"):
    m = smf.ols("GI_change ~ log2_games + " + KONTROL, data=alt).fit(cov_type="HC3")
    grup.append({"age_group": g, "n": int(m.nobs), "beta": m.params["log2_games"],
                 "se": m.bse["log2_games"], "p": m.pvalues["log2_games"]})
grup = pd.DataFrame(grup).round(4)
print(grup)
grup.to_csv(OUT / "ek_C_yas_grubu.csv", index=False)

# ---------------------------------------------------------------------
# D) DUYARLILIK
# ---------------------------------------------------------------------
baslik("D) DUYARLILIK ANALIZLERI")
d1 = smf.ols("GI_change ~ log2_games + " + KONTROL, data=df[df["games_T1T2"] > 0]).fit(cov_type="HC3")
d2 = smf.ols("GI_change ~ log2_games + C(age_group) + C(gender_c, Treatment('f')) + C(edu_c) + GI1 + log2_pre",
             data=df).fit(cov_type="HC3")
d3 = smf.ols("GI2 ~ log2_games + " + KONTROL, data=df).fit(cov_type="HC3")
d4 = smf.ols("GI_change ~ log2_games + " + KONTROL,
             data=df.dropna(subset=["gender", "education"])).fit(cov_type="HC3")
duy = pd.DataFrame({
    "analiz": ["Ana (ref=f)", "0 oyun cikarildi", "age yerine age_group",
               "Bagimli = GI2 (ANCOVA)", "Eksik cinsiyet/egitim cikarildi"],
    "n": [int(m.nobs) for m in (ana, d1, d2, d3, d4)],
    "beta": [m.params["log2_games"] for m in (ana, d1, d2, d3, d4)],
    "se": [m.bse["log2_games"] for m in (ana, d1, d2, d3, d4)],
}).round(4)
print(duy)
duy.to_csv(OUT / "ek_D_duyarlilik.csv", index=False)

# ---------------------------------------------------------------------
# E) ML: 5 KATLI ÇAPRAZ DOĞRULAMA + BOOTSTRAP
# ---------------------------------------------------------------------
baslik("E) ML: 5 katli capraz dogrulama (GI2 tahmini)")
SAY = ["age", "GI1", "log2_pre"]
KAT = ["gender_c", "edu_c"]


def pipe(model, sayisal):
    prep = ColumnTransformer([("num", StandardScaler(), sayisal),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), KAT)])
    reg = Ridge(alpha=1.0) if model == "Ridge" else HistGradientBoostingRegressor(random_state=SEED)
    return Pipeline([("prep", prep), ("model", reg)])


kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
cv = []
for k, (tr, te) in enumerate(kf.split(df)):
    a, t = df.iloc[tr], df.iloc[te]
    for model in ["Ridge", "HistGradBoost"]:
        r2 = {}
        for ad, sayisal in [("yok", SAY), ("var", SAY + ["log2_games"])]:
            p = pipe(model, sayisal).fit(a[sayisal + KAT], a["GI2"])
            r2[ad] = r2_score(t["GI2"], p.predict(t[sayisal + KAT]))
        cv.append({"kat": k + 1, "model": model, "R2_yok": r2["yok"], "R2_var": r2["var"],
                   "artis": r2["var"] - r2["yok"]})
    print("  kat", k + 1, "bitti")
cv = pd.DataFrame(cv)
print(cv.round(4))
print("\nOrtalama (std):")
print(cv.groupby("model")[["R2_yok", "R2_var", "artis"]].agg(["mean", "std"]).round(4))
cv.to_csv(OUT / "ek_E_cv.csv", index=False)

print("\nBootstrap %95 GA (HistGradBoost, 02 ile ayni test bolmesi, 1000 tekrar):")
train, test = train_test_split(df, test_size=0.2, random_state=SEED)
p0 = pipe("HistGradBoost", SAY).fit(train[SAY + KAT], train["GI2"])
p1 = pipe("HistGradBoost", SAY + ["log2_games"]).fit(train[SAY + ["log2_games"] + KAT], train["GI2"])
y = test["GI2"].to_numpy()
t0 = p0.predict(test[SAY + KAT])
t1 = p1.predict(test[SAY + ["log2_games"] + KAT])
rng = np.random.default_rng(SEED)
farklar = []
for _ in range(1000):
    i = rng.integers(0, len(y), len(y))
    farklar.append(r2_score(y[i], t1[i]) - r2_score(y[i], t0[i]))
farklar = np.array(farklar)
print("R2 artisi: %.4f   %%95 GA: [%.4f, %.4f]"
      % (r2_score(y, t1) - r2_score(y, t0), np.percentile(farklar, 2.5), np.percentile(farklar, 97.5)))

baslik("BITTI. Ek tablolar: " + str(OUT) + "\\ek_*.csv")
