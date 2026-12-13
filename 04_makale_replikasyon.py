# -*- coding: utf-8 -*-
# 04_makale_replikasyon.py
# Amaç: Osman ve ark. (2023) makalesindeki doz-yanıt fonksiyonunu yeniden tahmin etmek
#   GI_change = a + (b - a) * (1 - exp(-c * games_T1T2))
#   a = sıfır oyunda beklenen artış, b = asimptot, c = artış hızı
# Makalenin raporladığı değerler: a = 1.403, b = 4.513, c = 0.0058
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

BASE = Path(os.environ.get("OSMAN_BASE", Path(__file__).resolve().parent))
(BASE / "outputs").mkdir(parents=True, exist_ok=True)
df = pd.read_csv(BASE / "data" / "raw" / "osman.csv")
df = df[df["games_preT1"] <= 25]
x = df["games_T1T2"].to_numpy(dtype=float)
y = df["GI_change"].to_numpy(dtype=float)


def dr(g, a, b, c):
    return a + (b - a) * (1 - np.exp(-c * g))


par, cov = curve_fit(dr, x, y, p0=[1.5, 4.5, 0.005], maxfev=20000)
se = np.sqrt(np.diag(cov))
tablo = pd.DataFrame({"parametre": ["a (tekrar test)", "b (asimptot)", "c (hiz)"],
                      "bizim": par, "SE": se, "makale": [1.403, 4.513, 0.0058]})
print(tablo.round(4))
print("Transfer (b - a): %.3f   makale: 3.110" % (par[1] - par[0]))
print("1/c (artisin %%63'u kacinci oyunda): %.0f   makale: ~172" % (1 / par[2]))
r2_exp = 1 - np.sum((y - dr(x, *par)) ** 2) / np.sum((y - y.mean()) ** 2)
print("Kontrolsuz R2 (ustel model): %.4f" % r2_exp)
print("<=25 oyun ortalama GI_change: %.3f   makale: 1.529" % y[x <= 25].mean())
print(">=1000 oyun ortalama GI_change: %.3f" % y[x >= 1000].mean())
tablo.to_csv(BASE / "outputs" / "ek_F_makale_replikasyon.csv", index=False)
