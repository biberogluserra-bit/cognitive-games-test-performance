# -*- coding: utf-8 -*-
"""Dijital oyunlar ve bilişsel performans | 05 • Bağımsız kontrol

IDLE (Python 3.12) ile açıp F5'e basın. Dosya hiçbir veriyi değiştirmez.
Varsayılan konum bu dosyanın bulunduğu proje dizinidir.
Başka bilgisayarda bu dosyayı data ve outputs klasörlerinin yanına koyabilirsiniz.
Gereken paketler: numpy, pandas, scipy, statsmodels, patsy ve scikit-learn.
02–04'teki sonuçların yorumu için ek kontroller. Ana analizi buradan çağırmaz.
"""
from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm
from patsy import build_design_matrices
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split, KFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline

SEED = 20261213
here = Path(__file__).resolve().parent
base = here
base = Path(os.environ.get("OSMAN_BASE", base))
raw = pd.read_csv(base / "data/raw/osman.csv")
assert raw.user_id.is_unique, "Tekrarlayan kullanıcılar var. Önce veri kaynağını kontrol edin."
assert np.allclose(raw.GI2 - raw.GI1, raw.GI_change, atol=1e-9, rtol=0)
d = raw.loc[raw.games_preT1 <= 25].reset_index(drop=True)
saved = base / "data/processed/analiz_ana_orneklem.csv"
if saved.is_file():
    ref = pd.read_csv(saved)
    pd.testing.assert_frame_equal(d, ref[d.columns], check_exact=False, atol=1e-11, rtol=1e-11)
    print("Kaydedilen analiz dosyasındaki 19 ham sütun ve satır sırası eşleşti.")
    del ref
print("Ham ve ana örneklem", raw.shape, d.shape)
for label, tmp in [("Tüm katılımcılar", raw), ("Ana örneklem", d)]:
    print(label, "| medyan ve en fazla oyun", tmp.games_T1T2.median(), tmp.games_T1T2.max(),
          "| ortalama değişim", round(tmp.GI_change.mean(), 4))
d["sex"] = d.gender.fillna("bilinmiyor")
d["edu"] = d.education.astype("Int64").astype("string").fillna("bilinmiyor").astype(object)
d["pre"] = np.log2(1 + d.games_preT1)
d["x"] = np.log2(1 + d.games_T1T2)
d["a"] = d.age - d.age.mean()
d["g"] = d.GI1 - d.GI1.mean()
print("Oyun değişkeninde çarpıklık, ham ve log2", d.games_T1T2.skew(), d.x.skew())

print("\n1. Oyun sayısı ile puan değişimi arasındaki ilişki")
controls = "a + g + pre + C(sex) + C(edu)"
def model(terms, data=d):
    return ols("GI_change ~ " + terms, data=data).fit(cov_type="HC3")

main = model("x + " + controls)
print("Oyun katsayısı, %95 HC3 güven aralığı, R²", main.params["x"],
      main.conf_int().loc["x"].to_numpy(), main.rsquared)
for label, fit in [("Log2", main), ("Esnek eğri", model("bs(x, df=4) + " + controls))]:
    # Aynı kontrol değerleriyle iki oyun düzeyindeki tahminleri çıkarırız.
    # Etkileşim olmadığı için fark, referans kişinin seçimine bağlı değildir.
    example = d.iloc[[0, 0]].copy()
    example["x"] = np.log2(1 + np.array([104, 353]))
    from patsy import dmatrix
    matrix = dmatrix(fit.model.formula.split("~")[1], d)
    assert matrix.design_info.column_names == fit.model.exog_names
    design = build_design_matrices([matrix.design_info], example)[0]
    test = fit.t_test(design[1] - design[0])
    print(label, "| 353 ile 104 arasındaki düzeltilmiş fark ve %95 GA",
          test.effect.item(), test.conf_int().ravel())

# HC3 standart hatayı düzeltir. Gözlem etkisi ayrıca ölçülür.
influence = main.get_influence()
h = influence.hat_matrix_diag
cook = influence.cooks_distance[0]
coef_idx = main.model.exog_names.index("x")
# Bir gözlem çıkarıldığında katsayıdaki değişimin mutlak değeri.
delta = np.abs(main.model.pinv_wexog[coef_idx] * main.resid.to_numpy() / (1-h))
print("En büyük Cook uzaklığı", cook.max(), "| en büyük tekil katsayı değişimi", delta.max())

print("\n2. Oyun ilişkisi yaşa göre farklılaşıyor mu?")
terms = "x + x:a + x:g + " + controls
for label, more in [("Doğrusal", ""), ("Yaş ve ilk puana kare terimleri eklendi", " + I(a**2) + I(g**2)")]:
    fit = model(terms + more)
    print(label, "| yaş etkileşimi, p", fit.params["x:a"], fit.pvalues["x:a"])
by_age = model("x * C(age_group) + " + controls)
indices = [i for i,name in enumerate(by_age.model.exog_names) if name.startswith("x:C(age_group)")]
assert len(indices) == 3
test = by_age.wald_test(np.eye(len(by_age.params))[indices], scalar=True)
print("Dört yaş grubunda oyun eğimleri için ortak HC3 Wald testi p", test.pvalue)

print("\n3. Makalenin Tablo 2 modeli ve ilk puanın eklenmesi")
cc = d.dropna(subset=["gender", "education"])
formula = "GI_change ~ C(age_group) + C(gender) + C(education) + x"
# Burada yayındaki klasik F testini aynen karşılaştırmak için HC3 kullanılmıyor.
for label, spec in [("Tablo 2", formula), ("Tablo 2 + GI1", formula + " + GI1")]:
    table = anova_lm(ols(spec, data=cc).fit(), typ=2)
    print(label, len(cc))
    print(table.loc[["C(education)", "C(gender)"], ["F", "PR(>F)"]])

print("\n4. Üstel eğri | ana örneklem, yaş grupları ve alt testler")
# Sadece nokta tahminleri. Makalenin bootstrap anlamlılık testlerini tekrarlamaz.
def curve(n,a,b,c):
    return a + (b-a)*(-np.expm1(-c*n))

def show_curve(part, col, title):
    params, _ = curve_fit(curve,part.games_T1T2.to_numpy(float),part[col].to_numpy(float),
                          p0=(1.6,4.7,0.0064), ftol=1e-13, xtol=1e-13, gtol=1e-12,
                          maxfev=5000)
    a,b,c = params
    print(f"{title:17s}  a={a:.4f}  b={b:.4f}  c={c:.6f}  b-a={b-a:.4f}")
show_curve(d,"GI_change","Genel puan")
for _,part in d.groupby("age_group"):
    show_curve(part, "GI_change", f"Yaş {part.age.min()}-{part.age.max()}")
for col in d.filter(regex="^change_nrm_"):
    if col == "change_nrm_GR":
        print("GR için makale zayıf uyum bildiriyor. Üstel parametreler yorumlanmadı.")
        continue
    show_curve(d, col, col.split("_")[-1])

print("\n5. Aynı kişilerde Ridge tahmininin ek katkısı")
idx = np.arange(len(d))
tr,te = train_test_split(idx,test_size=0.20,random_state=SEED)
assert not set(d.user_id.iloc[tr]).intersection(d.user_id.iloc[te])
cv = KFold(5,shuffle=True,random_state=SEED)
print("Testteki kişi sayısı ve ilk doğrulama katıyla örtüşme",len(te),
      len(np.intersect1d(te,next(cv.split(idx))[1])))
def compare(i,j,details=False):
    # Model yalnızca eğitim satırlarında öğrenir. Kimlik ve değişim sütunları girdi olamaz.
    scores=[]
    for add in [False,True]:
        num=["age","GI1","pre"] + (["x"] if add else [])
        cat=["sex","edu"]
        preprocessor=ColumnTransformer([("num", StandardScaler(),num),
                                        ("cat", OneHotEncoder(handle_unknown="ignore"),cat)])
        pipe=make_pipeline(preprocessor,Ridge(alpha=1.0))
        X=d[num+cat]
        y=d.GI2
        pred=pipe.fit(X.iloc[i],y.iloc[i]).predict(X.iloc[j])
        r2=r2_score(y.iloc[j],pred)
        scores.append(r2)
        if details:
            mae=mean_absolute_error(y.iloc[j],pred)
            change_r2=r2_score(d.GI_change.iloc[j],pred-d.GI1.iloc[j])
            print("İki test arasındaki oyun sayısı", "var" if add else "yok",
                  f"| MAE={mae:.5f}  ikinci puan R²={r2:.6f}  değişim R²={change_r2:.6f}")
    return scores[1]-scores[0]

print("Test R² farkı",compare(tr,te,True))
print("Tüm örneklemde 5 katlı ortalama R² farkı",
      np.mean([compare(i,j) for i,j in cv.split(idx)]))
print("Sadece eğitim bölümünde 5 katlı ortalama R² farkı",
      np.mean([compare(tr[i],tr[j]) for i,j in cv.split(tr)]))
print("\nKontrol tamamlandı. Dosyalar değiştirilmedi.")
print("GI bilişsel test puanıdır. Gözlemsel ilişkiden nedensellik çıkarılamaz.")
