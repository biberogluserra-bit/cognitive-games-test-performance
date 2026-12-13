"""Makale ile slaytlardaki sayıları kaynak veriden ve 08 çıktısından sınar."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

base = Path(os.environ.get("OSMAN_BASE", Path(__file__).resolve().parent))
out = base / "outputs"
raw = pd.read_csv(base / "data/raw/osman.csv")
assert raw.shape == (213569, 19) and raw.user_id.is_unique
d = raw.loc[raw.games_preT1 <= 25].reset_index(drop=True).copy()
assert len(d) == 107005
np.testing.assert_allclose(d.GI2 - d.GI1, d.GI_change, atol=1e-9, rtol=0)
d["sex"] = d.gender.fillna("bilinmiyor").astype(str)
d["edu"] = d.education.map(lambda t: "bilinmiyor" if pd.isna(t) else str(int(t)))
d["x"] = np.log2(1 + d.games_T1T2)
d["pre"] = np.log2(1 + d.games_preT1)
a, b = d.games_T1T2.quantile([.25, .75]).astype(int)
assert (a, b) == (104, 353)
control = " ~ x + age + C(sex) + C(edu) + GI1 + pre"


def contrast(y):
    model = smf.ols(y + control, data=d, missing="raise").fit(cov_type="HC3")
    delta = np.log2((1 + b) / (1 + a))
    change = float(model.params["x"] * delta)
    # Oyun sayısı dışındaki bütün terimler aynı kalır. Kukla değişkenler
    # dahil, her satırda yalnızca x sütununu değiştirip ortalamasını alıyoruz.
    predictions = []
    j = model.model.exog_names.index("x")
    matrix = model.model.exog.copy()
    for games in (a, b):
        matrix[:, j] = np.log2(1 + games)
        predictions.append(float((matrix @ model.params.to_numpy()).mean()))
    np.testing.assert_allclose(predictions[1] - predictions[0], change, atol=1e-9)
    lo, hi = model.conf_int().loc["x"] * delta
    return [*predictions, change, lo, hi]


rows = []
for skill in ["GI", "AR", "FVMS", "PM", "DSC", "TMA", "RVMS", "TMB", "GR"]:
    rows.append([skill, *contrast("GI_change" if skill == "GI" else "change_nrm_" + skill)])
table = pd.DataFrame(rows, columns=["Ölçü", "104 oyun", "353 oyun", "Fark", "Alt %95", "Üst %95"])
np.testing.assert_allclose(table.iloc[0, 1:].astype(float), [2.97, 3.96, .99, .95, 1.03], atol=.005)
np.testing.assert_allclose(table.Fark.iloc[1:], [1.039, .794, .786, .763, .713, .681, .631, .167], atol=.0005)
zero = d[d.games_T1T2 == 0]
assert len(zero) == 918 and (d.GI_change > 0).sum() == 74485
np.testing.assert_allclose([d.GI1.mean(), d.GI2.mean(), d.GI_change.mean(), zero.GI_change.mean()],
                           [102.09, 105.50, 3.41, 1.45], atol=.005)
print("Aynı kişilerin ortalamaları", d.GI1.mean(), d.GI2.mean(), d.GI_change.mean())
print(table.round(4).to_string(index=False))
folders = sorted(out.glob("kontrol_08*/02_A3_ve_kisi_bazinda_hata.csv"))
if not folders:
    raise SystemExit("Önce 08_ek_kontrol.py dosyasını çalıştırın.")
errors = pd.read_csv(folders[-1], sep=";", decimal=",")
ridge = errors.set_index("Model").loc["Ridge"]
mae0, mae1 = ridge["MAE temel"], ridge["MAE oyunlu"]
pct = (mae0 - mae1) / mae0 * 100
np.testing.assert_allclose([mae0, mae1, pct], [5.1729, 5.1097, 1.2225], atol=.0001)
assert (ridge["Daha yakın"], ridge["Daha uzak"], ridge["Eşit"]) == (11331, 10070, 0)
assert (errors["Daha yakın"] + errors["Daha uzak"] + errors["Eşit"] == 21401).all()
print(f"Ridge MAE azalması {mae0-mae1:.4f} puan, %{pct:.2f}")
print("Daha yakın ve daha uzak tahmin sayıları", ridge["Daha yakın"], ridge["Daha uzak"])
table.to_csv(out / "09_oyun_karsilastirmasi.csv", sep=";", decimal=",",
             index=False, encoding="utf-8-sig", float_format="%.7f")
print("Makale ve sunumdaki ana değerler doğrulandı.")

