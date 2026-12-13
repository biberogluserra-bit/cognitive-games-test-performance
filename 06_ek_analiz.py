# -*- coding: utf-8 -*-

# =====================================================================

# 06_ek_analiz.py

# Amaç: Osman ve ark. (2023) Tablo 4 (yaş) ve Tablo 5 (beceriler)

#       üstel doz-yanıt modellerini yeniden üretmek.

#   Model:  ΔY = I + T * (1 - exp(-R * N))

#     I = kesişim (0 oyunda beklenen değişim)

#     T = asimptot - kesişim (oyunla ilişkili ek artış, "transfer")

#     R = hız (N = T1-T2 arası oyun sayısı)

#   Bootstrap: 1000 tekrar, iadeli örnekleme, yüzdelik %95 GA

#     - Yaş: her yaş grubunun kişi sayısı korunur (tabakalı)

#     - Beceri: her tekrarda tek katılımcı örneklemi, 7 beceride ortak

#   Beceri ikili karşılaştırmaları: Benjamini-Hochberg (21 test / parametre)

#   Breusch-Pagan: OLS ana modeli ve üstel GI modeli kalıntıları

# Not: Gözlemsel veri; sonuçlar ilişkidir, nedensellik iddiası yoktur.

# Mevcut dosyalar değiştirilmez; çıktılar outputs\06_* olarak kaydedilir.

# Süre: yaklaşık 5-15 dakika (bootstrap).

# =====================================================================



import os

import itertools

import warnings

from pathlib import Path



import numpy as np

import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.optimize import curve_fit

import statsmodels.formula.api as smf

from statsmodels.stats.diagnostic import het_breuschpagan

from statsmodels.stats.multitest import multipletests



# Uyum uyarılarını görünür tut.
warnings.filterwarnings("default")

SEED = 20261213

B = 1000

BASE = Path(os.environ.get("OSMAN_BASE", Path(__file__).resolve().parent))

OUT = BASE / "outputs"

FIG = OUT / "figures"

FIG.mkdir(parents=True, exist_ok=True)

pd.set_option("display.width", 200)

pd.set_option("display.max_columns", 30)

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,

                     "savefig.dpi": 300, "figure.dpi": 100})



YAS_ETIKET = {1: "18-40", 2: "41-55", 3: "56-70", 4: "71-89"}

BECERI = {"AR": "Arithmetic Reasoning", "DSC": "Digit Symbol Coding",

          "FVMS": "Forward Visual Memory Span", "RVMS": "Reverse Visual Memory Span",

          "TMA": "Trail Making A", "TMB": "Trail Making B", "PM": "Progressive Matrices"}

# Makale Tablo 4 (referans 18-40; diğerleri referansa göre fark)

MAKALE_T4 = pd.DataFrame({

    "yas": ["18-40", "41-55", "56-70", "71-89"],

    "I": [2.0485, -0.6801, -0.8909, -1.6196],

    "R": [0.00522, 0.00065, 0.00074, 0.00157],

    "T": [3.0370, 0.1187, 0.0728, 0.3256]})

# Makale Tablo 5

MAKALE_T5 = pd.DataFrame({

    "beceri": ["AR", "DSC", "FVMS", "RVMS", "TMA", "TMB", "PM"],

    "I": [0.4214, 1.0587, 0.9810, 0.4369, 1.3657, 1.0274, 0.5450],

    "R": [0.00559, 0.00445, 0.00581, 0.00729, 0.00266, 0.00650, 0.00452],

    "T": [3.6207, 2.5728, 2.5262, 2.1506, 2.5057, 1.9667, 2.5441]})





def baslik(metin):

    print("\n" + "=" * 70)

    print(metin)

    print("=" * 70)





def dr(n, i, t, r):

    return i + t * (1 - np.exp(-r * n))





def dr_jac(n, i, t, r):

    e = np.exp(-r * n)

    return np.column_stack([np.ones_like(n), 1 - e, t * n * e])





def uydur(n, y, p0=(1.5, 3.0, 0.005)):

    """Doğrusal olmayan en küçük kareler (R'daki nls'in karşılığı). [I, T, R] döner."""

    p, _ = curve_fit(dr, n, y, p0=p0, jac=dr_jac, maxfev=20000)

    return p





# Bu dosyada orijinal ampirik kuyruk oranları saklanır. Sıfır, karşı
# kuyrukta örnek gözlenmediği anlamına gelir. Ayrıca 07 koduna bakın.
def gk(x):

    """Yüzdelik %95 güven aralığı ve iki yönlü bootstrap p-değeri (0'a göre)."""

    x = x[~np.isnan(x)]

    lo, hi = np.percentile(x, [2.5, 97.5])

    p = min(1.0, 2 * min((x <= 0).mean(), (x >= 0).mean()))

    return lo, hi, p





rng = np.random.default_rng(SEED)

df_raw = pd.read_csv(BASE / "data" / "raw" / "osman.csv")

df = df_raw[df_raw["games_preT1"] <= 25].copy()

print("Ana orneklem:", df.shape)



# ---------------------------------------------------------------------

# 1) TABLO 4: YAŞ GRUPLARI (tam demografik bilgisi olanlar)

# ---------------------------------------------------------------------

baslik("1) TABLO 4 - YAS GRUPLARI (usstel model, 1000 tabakali bootstrap)")

dy = df.dropna(subset=["age", "gender", "education"]).copy()

print("Yas analizi orneklemi:", len(dy), "(makale: 93562)")

print(dy["age_group"].value_counts().sort_index().rename(index=YAS_ETIKET),

      "\n(makale: 23276 / 26727 / 35510 / 8049)")

print("age_group kodu - yas araligi kontrolu:")

print(dy.groupby("age_group")["age"].agg(["min", "max"]))



gruplar = sorted(dy["age_group"].unique())

veri_g = {g: (dy.loc[dy["age_group"] == g, "games_T1T2"].to_numpy(float),

              dy.loc[dy["age_group"] == g, "GI_change"].to_numpy(float)) for g in gruplar}

nokta = {g: uydur(*veri_g[g]) for g in gruplar}



boot_yas = {g: np.full((B, 3), np.nan) for g in gruplar}

for b in range(B):

    for g in gruplar:

        n, y = veri_g[g]

        idx = rng.integers(0, len(n), len(n))

        try:

            boot_yas[g][b] = uydur(n[idx], y[idx], p0=nokta[g])

        except RuntimeError:

            pass

    if (b + 1) % 100 == 0:

        print("  yas bootstrap:", b + 1, "/", B)



ref = gruplar[0]

satir = []

for g in gruplar:

    for k, ad in enumerate(["I", "T", "R"]):

        if g == ref:

            tahmin, dagilim = nokta[g][k], boot_yas[g][:, k]

        else:

            tahmin = nokta[g][k] - nokta[ref][k]

            dagilim = boot_yas[g][:, k] - boot_yas[ref][:, k]

        lo, hi, p = gk(dagilim)

        mk = MAKALE_T4.loc[MAKALE_T4["yas"] == YAS_ETIKET[g], ad].iloc[0]

        satir.append({"yas": YAS_ETIKET[g], "tur": "referans" if g == ref else "referansa fark",

                      "parametre": ad, "tahmin": tahmin, "GA_alt": lo, "GA_ust": hi,

                      "p_boot": p, "makale": mk})

t4 = pd.DataFrame(satir)

t4["p_BH_9test"] = np.nan

fark = t4["tur"] == "referansa fark"

t4.loc[fark, "p_BH_9test"] = multipletests(t4.loc[fark, "p_boot"], method="fdr_bh")[1]

print(t4.round(5).to_string(index=False))

print("Basarisiz bootstrap uyumu:", {YAS_ETIKET[g]: int(np.isnan(boot_yas[g][:, 0]).sum()) for g in gruplar})

t4.to_csv(OUT / "06_tablo4_yas.csv", index=False)



# ---------------------------------------------------------------------

# 2) TABLO 5: 7 BECERİ (GR hariç) + GR uyum kontrolü

# ---------------------------------------------------------------------

baslik("2) TABLO 5 - BECERILER (usstel model, 1000 ortak bootstrap)")

N = df["games_T1T2"].to_numpy(float)

Y = {s: df["change_nrm_" + s].to_numpy(float) for s in BECERI}

nokta_s = {s: uydur(N, Y[s]) for s in BECERI}



# GR neden dışarıda? Uyum ve parametre belirsizliğini göster

try:

    p_gr, cov_gr = curve_fit(dr, N, df["change_nrm_GR"].to_numpy(float), p0=(1.5, 1.0, 0.005),

                             jac=dr_jac, maxfev=20000)

    print("GR uyumu: I=%.3f T=%.3f R=%.5f | SE: %s"

          % (p_gr[0], p_gr[1], p_gr[2], np.round(np.sqrt(np.diag(cov_gr)), 4)))

except RuntimeError as e:

    print("GR uyumu yakinsamadi:", e)



boot_s = {s: np.full((B, 3), np.nan) for s in BECERI}

for b in range(B):

    idx = rng.integers(0, len(N), len(N))      # 7 beceri için ortak katılımcı örneklemi

    for s in BECERI:

        try:

            boot_s[s][b] = uydur(N[idx], Y[s][idx], p0=nokta_s[s])

        except RuntimeError:

            pass

    if (b + 1) % 100 == 0:

        print("  beceri bootstrap:", b + 1, "/", B)



satir = []

for s in BECERI:

    for k, ad in enumerate(["I", "T", "R"]):

        lo, hi, _ = gk(boot_s[s][:, k])

        mk = MAKALE_T5.loc[MAKALE_T5["beceri"] == s, ad].iloc[0]

        satir.append({"beceri": s, "parametre": ad, "tahmin": nokta_s[s][k],

                      "GA_alt": lo, "GA_ust": hi, "makale": mk})

t5 = pd.DataFrame(satir)

print(t5.round(5).to_string(index=False))

print("Basarisiz bootstrap uyumu:", {s: int(np.isnan(boot_s[s][:, 0]).sum()) for s in BECERI})

t5.to_csv(OUT / "06_tablo5_beceri.csv", index=False)



# İkili karşılaştırmalar (21 çift x 3 parametre), BH her parametre içinde

satir = []

for s1, s2 in itertools.combinations(BECERI, 2):

    for k, ad in enumerate(["I", "T", "R"]):

        d = boot_s[s1][:, k] - boot_s[s2][:, k]

        lo, hi, p = gk(d)

        satir.append({"beceri_1": s1, "beceri_2": s2, "parametre": ad,

                      "fark": nokta_s[s1][k] - nokta_s[s2][k], "GA_alt": lo, "GA_ust": hi, "p_boot": p})

ikili = pd.DataFrame(satir)

ikili["p_BH"] = ikili.groupby("parametre")["p_boot"].transform(lambda p: multipletests(p, method="fdr_bh")[1])

ikili["anlamli_BH_0.05"] = ikili["p_BH"] < 0.05

print("\nBH sonrasi anlamli ikili fark sayisi (21 icinden):")

print(ikili.groupby("parametre")["anlamli_BH_0.05"].sum())

ikili.to_csv(OUT / "06_beceri_ikili_BH.csv", index=False)



# ---------------------------------------------------------------------

# 3) BREUSCH-PAGAN

# ---------------------------------------------------------------------

baslik("3) BREUSCH-PAGAN DEGISEN VARYANS TESTI")

df["gender_c"] = df["gender"].fillna("bilinmiyor").astype(str)

df["edu_c"] = df["education"].map(lambda v: "bilinmiyor" if pd.isna(v) else str(int(v)))

df["log2_games"] = np.log2(1 + df["games_T1T2"])

df["log2_pre"] = np.log2(1 + df["games_preT1"])

ols = smf.ols("GI_change ~ log2_games + age + C(gender_c, Treatment('f')) + C(edu_c) + GI1 + log2_pre",

              data=df).fit()

bp1 = het_breuschpagan(ols.resid, ols.model.exog)

gi_p = uydur(N, df["GI_change"].to_numpy(float))

res_exp = df["GI_change"].to_numpy(float) - dr(N, *gi_p)

exog_exp = np.column_stack([np.ones_like(N), N, df["log2_games"].to_numpy()])

bp2 = het_breuschpagan(res_exp, exog_exp)

bp = pd.DataFrame({"model": ["OLS ana model (log2 + kontroller)", "Ustel GI modeli (oyun, log2 oyun)"],

                   "LM": [bp1[0], bp2[0]], "LM_p": [bp1[1], bp2[1]],

                   "F": [bp1[2], bp2[2]], "F_p": [bp1[3], bp2[3]]})

print(bp.to_string(index=False))

print("Yorum: p < 0.05 ise varyans sabit degil; bu nedenle HC3 / bootstrap GA kullaniyoruz.")

bp.to_csv(OUT / "06_breusch_pagan.csv", index=False)



# ---------------------------------------------------------------------

# 4) AKADEMİK GRAFİKLER

# ---------------------------------------------------------------------

baslik("4) GRAFIKLER")

renk = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02", "#a6761d"]

izgara = np.linspace(0, 1500, 300)



# Şekil 1: yaş gruplarına göre doz-yanıt (20 eşit dilim ortalaması + model eğrisi)

fig, ax = plt.subplots(figsize=(6.5, 4.2))

for j, g in enumerate(gruplar):

    n, y = veri_g[g]

    d = pd.DataFrame({"n": n, "y": y})

    d["bin"] = pd.qcut(d["n"], 20, duplicates="drop")

    m = d.groupby("bin", observed=True).agg(n=("n", "mean"), y=("y", "mean"))

    ax.scatter(m["n"], m["y"], s=12, color=renk[j], alpha=0.8)

    ax.plot(izgara, dr(izgara, *nokta[g]), color=renk[j], label=YAS_ETIKET[g])

ax.set_xlim(0, 1500)

ax.set_xlabel("T1-T2 arasi oynanan oyun sayisi")

ax.set_ylabel("GI degisimi (T2 - T1)")

ax.set_title("Yas gruplarina gore doz-yanit iliskisi")

ax.legend(title="Yas grubu", frameon=False)

fig.tight_layout()

fig.savefig(FIG / "06_sekil1_yas_doz_yanit.png")

plt.close(fig)



# Şekil 2: yaş grubu parametreleri (%95 GA)

fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))

for k, ad in enumerate(["I", "T", "R"]):

    est = [nokta[g][k] for g in gruplar]

    lo = [np.nanpercentile(boot_yas[g][:, k], 2.5) for g in gruplar]

    hi = [np.nanpercentile(boot_yas[g][:, k], 97.5) for g in gruplar]

    x = np.arange(len(gruplar))

    axes[k].errorbar(x, est, yerr=[np.subtract(est, lo), np.subtract(hi, est)], fmt="o", color="k", capsize=3)

    axes[k].set_xticks(x, [YAS_ETIKET[g] for g in gruplar])

    axes[k].set_title({"I": "Kesisim (tekrar test)", "T": "Asimptot - kesisim", "R": "Hiz"}[ad])

fig.suptitle("Yas gruplarina gore ustel model parametreleri (%95 bootstrap GA)")

fig.tight_layout()

fig.savefig(FIG / "06_sekil2_yas_parametreler.png")

plt.close(fig)



# Şekil 3: beceri parametreleri, bizim vs makale

fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))

for k, ad in enumerate(["I", "T", "R"]):

    alt = t5[t5["parametre"] == ad].reset_index(drop=True)

    x = np.arange(len(alt))

    axes[k].errorbar(x, alt["tahmin"], yerr=[alt["tahmin"] - alt["GA_alt"], alt["GA_ust"] - alt["tahmin"]],

                     fmt="o", color="k", capsize=3, label="Bu calisma")

    axes[k].scatter(x + 0.2, alt["makale"], marker="x", color="red", label="Makale")

    axes[k].set_xticks(x, alt["beceri"], rotation=45)

    axes[k].set_title({"I": "Kesisim (tekrar test)", "T": "Asimptot - kesisim", "R": "Hiz"}[ad])

axes[0].legend(frameon=False, fontsize=8)

fig.suptitle("Beceri bazinda ustel model parametreleri (%95 bootstrap GA)")

fig.tight_layout()

fig.savefig(FIG / "06_sekil3_beceri_parametreler.png")

plt.close(fig)



# Şekil 4: beceri doz-yanıt eğrileri

fig, ax = plt.subplots(figsize=(6.5, 4.2))

for j, s in enumerate(BECERI):

    ax.plot(izgara, dr(izgara, *nokta_s[s]), color=renk[j], label=s)

ax.set_xlim(0, 1500)

ax.set_xlabel("T1-T2 arasi oynanan oyun sayisi")

ax.set_ylabel("Beceri puani degisimi (olcekli)")

ax.set_title("Beceri bazinda tahmin edilen doz-yanit egrileri")

ax.legend(ncol=2, frameon=False, fontsize=8)

fig.tight_layout()

fig.savefig(FIG / "06_sekil4_beceri_egriler.png")

plt.close(fig)

print("Grafikler kaydedildi:", FIG)



# ---------------------------------------------------------------------

# 5) MAKALE İLE KARŞILAŞTIRMA ÖZETİ

# ---------------------------------------------------------------------

baslik("5) MAKALE ILE KARSILASTIRMA")

k4 = t4[["yas", "parametre", "tahmin", "makale"]].copy()

k4["fark"] = k4["tahmin"] - k4["makale"]

print("Tablo 4 (yas):")

print(k4.round(5).to_string(index=False))

k5 = t5[["beceri", "parametre", "tahmin", "makale"]].copy()

k5["fark"] = k5["tahmin"] - k5["makale"]

print("\nTablo 5 (beceri):")

print(k5.round(5).to_string(index=False))

print("\nMakale degeri bizim %95 GA icinde mi?")

print("  Tablo 5:", int(((t5["makale"] >= t5["GA_alt"]) & (t5["makale"] <= t5["GA_ust"])).sum()), "/", len(t5))

print("p_boot=0 gözlendiğinde karşı kuyrukta örnek yoktur. 07 kontrolüne bakın.")
print("Not: Bulgular gozlemsel iliskidir; nedensellik iddiasi yoktur.")

baslik("BITTI. CSV: outputs\\06_*.csv  Grafikler: outputs\\figures\\06_*.png")
