# -*- coding: utf-8 -*-
"""01 • Ham veri okuma ve başlangıç kontrolleri. Dosya yazmaz."""
import os
from pathlib import Path
import pandas as pd
BASE = Path(os.environ.get("OSMAN_BASE", Path(__file__).resolve().parent))
df_raw = pd.read_csv(BASE / "data" / "raw" / "osman.csv")

# 2) Satır ve sütun sayısı
print(df_raw.shape)  # beklenen: (213569, 19)

# 3) Sütun isimleri
print(list(df_raw.columns))

# 4) Her kullanıcı (user_id) sadece bir kez mi geçiyor?
print(df_raw["user_id"].is_unique)  # beklenen: True

# 5) Her sütundaki eksik (boş) değer sayısı
print(df_raw.isna().sum())  # beklenen: gender 15201, education 20591, diğerleri 0

# =====================================================================
