# -*- coding: utf-8 -*-
"""İlk puan, tahmin başarısı ve kişi bazında ek kontroller.
Çalıştırma sırası için README.md dosyasına bakın.
Python 3.12 ve requirements.txt ortamıyla çalışır.
OSMAN_BASE ayarlanmışsa ham veri ve çıktılar için o dizini kullanır.
Bu dosya bireysel kayıtları yazmaz ve önceki analiz dosyalarını değiştirmez.
"""
import os
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 20261213
HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("OSMAN_BASE", HERE)).expanduser()
RAW = BASE / 'data' / 'raw' / 'osman.csv'
if not RAW.is_file():
    raise FileNotFoundError("Kaynak veri bulunamadı. Dosyanın konumunu kontrol edin. " + str(RAW))
data = pd.read_csv(RAW)
assert data.user_id.is_unique and len(data) == 213569
d = data[data.games_preT1 <= 25].reset_index(drop=True).copy()
assert len(d) == 107005
assert np.allclose(d.GI2 - d.GI1, d.GI_change, atol=1e-9, rtol=0)
d['sex'] = d.gender.fillna('bilinmiyor').astype(str)
d['edu'] = d.education.map(lambda v: 'bilinmiyor' if pd.isna(v) else str(int(v)))
d['x'] = np.log2(1 + d.games_T1T2)
d['pre'] = np.log2(1 + d.games_preT1)
d['a'] = d.age - d.age.mean()
d['g'] = d.GI1 - d.GI1.mean()

# H1. GI1'i tek başına çıkarmak önceki oyun deneyimini sabit tutar.
h1 = []
models = [('Yalnız oyun sayısı', 'x'),
          ('Oyun ve demografi', 'x + a + C(sex) + C(edu)'),
          ('Yalnız ilk puan çıkarıldı', 'x + a + C(sex) + C(edu) + pre'),
          ('Ana model', 'x + a + C(sex) + C(edu) + pre + g')]
factor = np.log2(354 / 105)
for label, formula in models:
    m = smf.ols('GI_change ~ ' + formula, d, missing='raise').fit(cov_type='HC3')
    b = m.params['x']
    low, high = m.conf_int().loc['x']
    h1.append([label, int(m.nobs), b, low, high, factor*b, factor*low, factor*high, m.rsquared])
h1 = pd.DataFrame(h1, columns=['Model','Kişi','Beta','Beta alt','Beta üst','353 eksi 104',
                                'Fark alt','Fark üst','R2'])
print(h1.round(5).to_string(index=False), flush=True)

# H2. İki model sürümü tüm denemelerde aynı kişilerle eğitilir ve sınanır.
tr, te = train_test_split(np.arange(len(d)), test_size=.20, random_state=SEED)
train, test = d.iloc[tr], d.iloc[te]
assert len(test) == 21401 and not set(train.user_id).intersection(test.user_id)
y = test.GI2.to_numpy()
def estimate(model, use_games):
    cols = ['age','GI1','pre'] + (['x'] if use_games else [])
    prep = ColumnTransformer([('n', StandardScaler(), cols),
                              ('k', OneHotEncoder(handle_unknown='ignore'), ['sex','edu'])])
    pipe = make_pipeline(prep,model)
    return pipe.fit(train,train.GI2).predict(test)

def boot(diff):
    # Aynı kişi için iki hatanın farkı eşleştirmeyi korur.
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(50):
        idx = rng.integers(0,len(diff),size=(100,len(diff)))
        draws.append(diff[idx].mean(axis=1))
    return np.percentile(np.concatenate(draws),[2.5,97.5])

a3 = []
levels = []
simple = LinearRegression().fit(train[['GI1']],train.GI2).predict(test[['GI1']])
for title,p in [('İlk puanı aynen kullan', test.GI1.to_numpy()),
                ('İlk puan ve eğitimdeki ortanca değişim',test.GI1.to_numpy()+train.GI_change.median()),
                ('Sadece ilk puanla doğrusal regresyon',simple)]:
    levels.append([title,len(y),np.mean(abs(y-p)),r2_score(y,p)])
factories = [('Ridge',lambda: Ridge(alpha=1.)),
             ('Random Forest',lambda: RandomForestRegressor(n_estimators=100,min_samples_leaf=20,
                                                             random_state=SEED,n_jobs=4)),
             ('HistGradientBoosting',lambda: HistGradientBoostingRegressor(random_state=SEED))]
for label, factory in factories:
    p0 = estimate(factory(),False)
    p1 = estimate(factory(),True)
    a, b = np.abs(p0-y), np.abs(p1-y)
    diff = a-b
    lo, hi = boot(diff)
    a3.append([label,len(diff),a.mean(),b.mean(),diff.mean(),lo,hi,
               100*diff.mean()/a.mean(),(diff>0).sum(),(diff<0).sum(),(diff==0).sum(),
               100*(diff>0).mean(),np.median(diff)])
    print(label, 'MAE azalışı ve %95 GA', diff.mean(), lo,hi,flush=True)
    if label == 'Ridge':
        for title,p in [('Temel Ridge',p0),('Oyun sayılı Ridge',p1)]:
            levels.append([title,len(y),np.mean(abs(y-p)),r2_score(y,p)])
        # Oyun sayısı sınırlarını yalnız eğitim setinden öğren.
        cuts = train.games_T1T2.quantile([.25,.5,.75]).astype(int).tolist()
        ranges = [f'0–{cuts[0]}', f'{cuts[0]+1}–{cuts[1]}',
                  f'{cuts[1]+1}–{cuts[2]}',f'{cuts[2]+1} ve üzeri']
        group = pd.cut(test.games_T1T2,[-1,*cuts,np.inf],labels=ranges)
        desc = []
        for name in ranges:
            ix = (group == name).to_numpy()
            desc.append([name,int(ix.sum()),a[ix].mean(),b[ix].mean(),diff[ix].mean(),
                         (p0-y)[ix].mean(),(p1-y)[ix].mean()])
        assert sum(row[1] for row in desc)==len(test)
a3 = pd.DataFrame(a3,columns=['Model','Kişi','MAE temel','MAE oyunlu','MAE azalışı','Alt %95','Üst %95',
                              'Göreli azalış (%)','Daha yakın','Daha uzak','Eşit','Daha yakın (%)','Ortanca hata azalışı'])
levels = pd.DataFrame(levels,columns=['Karşılaştırma','Kişi','MAE','R2'])
groups = pd.DataFrame(desc,columns=['Eğitim çeyrekleriyle oyun sayısı','Kişi','Temel MAE','Oyunlu MAE',
                                    'MAE azalışı','Temel tahmin eksi gerçek','Oyunlu tahmin eksi gerçek'])
out = BASE / 'outputs' / ('kontrol_08_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
out.mkdir(parents=True,exist_ok=False)
for fn,table in [('01_GI1_duyarlilik',h1),('02_A3_ve_kisi_bazinda_hata',a3),
                 ('03_basit_karsilastirmalar',levels),('04_kesifsel_oyun_gruplari',groups)]:
    table.to_csv(out/(fn+'.csv'),encoding='utf-8-sig',index=False,sep=';',decimal=',',float_format='%.9f')
print('Sonuç klasörü',out)
