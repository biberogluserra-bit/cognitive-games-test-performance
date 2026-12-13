# -*- coding: utf-8 -*-
"""07 • Yaş ve beceri tablolarını doğrulama ve 10.000 tekrarlı duyarlılık analizi.

IDLE'da F5 ile çalıştırın. 06 sonuçlarını okur, sadece outputs/kontrol_07 içine yazar.
Tekrar örnekleme katılımcı düzeyindedir. Aynı oyun sayısındaki gözlemlerin
kareli hatası, grup içi sabit kareler toplamı ile ağırlıklı ortalama hatanın
toplamıdır. Bu özdeşlik sayesinde kişi bazlı en küçük kareler çözümünü daha
az satırla doğrulayabiliriz. Her tekrarda beceriler için aynı kişiler seçilir.
"""
import os
from hashlib import sha256
import numpy as np, pandas as pd, itertools, time
from pathlib import Path
from scipy.optimize import leastsq
from scipy.stats import false_discovery_control, chi2
P=Path(os.environ.get('OSMAN_BASE', Path(__file__).resolve().parent))
O=P/'outputs'
raw=P/'data/raw/osman.csv'
if sha256(raw.read_bytes()).hexdigest() != '27f69bf725d7e6b8d053a3afce236abce6d3c7766b38d67d0059d13e5882347b':
    print("Uyarı: Dosya özeti farklı. Veri sürümünü ve satır sırasını kontrol edin.")
d=pd.read_csv(raw)
assert d.user_id.is_unique
d=d.loc[d.games_preT1<=25].reset_index(drop=True)
cc=d.dropna(subset=['gender','education'])
seed=20261213
B=1000

tic=time.time()
names=['AR','DSC','FVMS','RVMS','TMA','TMB','PM']
param=['I','T','R']
def log(*x):print(*x,flush=True)
def pack(df,cols):
    x,ix=np.unique(df.games_T1T2.to_numpy(float),return_inverse=True)
    v=np.ascontiguousarray(df[cols].to_numpy(float).T)
    return x,ix,v
def solve(batch,start=None,rnd=None):
    x,ix,v=batch
    w=np.bincount(rnd.integers(0,len(ix),size=len(ix)),minlength=len(ix)) if rnd is not None else np.ones(len(ix))
    w=w.astype(float)
    m=np.bincount(ix,weights=w,minlength=len(x))
    take=m>0
    u=x[take]
    ws=np.sqrt(m[take])
    est=[]
    for j,y in enumerate(v):
        total=np.bincount(ix,weights=y*w,minlength=len(x))[take]
        sy=total/ws
        extra=np.sqrt(max(0,w@(y*y)-sy@sy))
        def residual(q):
            a,t,r=q
            return np.append(ws*(a-t*np.expm1(-r*u))-sy,extra)
        def jac(q):
            a,t,r=q
            exp=np.exp(-r*u)
            return np.array([np.append(ws,0),np.append(ws*(1-exp),0),np.append(ws*t*u*exp,0)])
        ini=[1.5,3.0,0.005] if start is None else start[j]
        p,cov,inf,msg,code=leastsq(residual,ini,Dfun=jac,col_deriv=True,maxfev=20000,full_output=True)
        if code not in (1,2,3,4) or not np.isfinite(p).all():raise ValueError(msg)
        est.append(p)
    return np.asarray(est)

ags=[pack(a,['GI_change']) for _,a in cc.groupby('age_group')]
sk=pack(d,['change_nrm_'+k for k in names])
baseA=np.stack([solve(a)[0] for a in ags])
baseS=solve(sk)
def minus(A):
    tmp=A.copy()
    tmp[...,1:,:]-=tmp[...,:1,:]
    return tmp
t4=pd.read_csv(O/'06_tablo4_yas.csv')
t5=pd.read_csv(O/'06_tablo5_beceri.csv')
pairs=pd.read_csv(O/'06_beceri_ikili_BH.csv')
def diff(a,b):return float(np.max(np.abs(np.asarray(a).ravel()-np.asarray(b).ravel())))
assert len(d)==107005 and len(cc)==93562
assert diff(minus(baseA),t4.tahmin)<1e-6 and diff(baseS,t5.tahmin)<1e-6

def block(n,random_state):
    rnd=np.random.default_rng(random_state)
    ages=np.stack([[solve(group,baseA[[i]],rnd)[0] for i,group in enumerate(ags)] for _ in range(n)])
    skills=np.stack([solve(sk,baseS,rnd) for _ in range(n)])
    assert np.isfinite(ages).all() and np.isfinite(skills).all()
    log("Tamamlanan tekrar ve tohum",n,random_state)
    return ages,skills

def contrasts(s):
    return np.stack([s[:,i]-s[:,j] for i,j in itertools.combinations(range(7),2)],axis=1)
def two_sided(M,offset=0):
    h=np.minimum((M<=0).sum(axis=0),(M>=0).sum(axis=0))
    return np.minimum(1,2*(h+offset)/(len(M)+offset))
def bh(p):
    return false_discovery_control(p,axis=0)
def save(data,name):
    data.to_csv(dest/name,index=False,encoding='utf-8-sig',sep=';',decimal=',',float_format='%.10g')

dest=O/'kontrol_07'
dest.mkdir(parents=True,exist_ok=True)
A0,S0=block(B,seed)
D0=contrasts(S0)
assert list(zip(pairs.beceri_1,pairs.beceri_2,pairs.parametre))==[(a,b,j) for a,b in itertools.combinations(names,2) for j in param]
checks=[]
for tag,table,sims,point in [('Yaş',t4,minus(A0),minus(baseA)),('Beceri',t5,S0,baseS),
        ('Beceri çiftleri',pairs,D0,contrasts(baseS[None])[0])]:
    lo,hi=np.percentile(sims,[2.5,97.5],axis=0)
    errs=[diff(point,table['tahmin' if 'tahmin' in table else 'fark']),diff(lo,table.GA_alt),diff(hi,table.GA_ust)]
    assert max(errs)<1e-5, (tag,errs)
    checks.append([tag,len(table),len(sims),*errs])
    if 'p_boot' in table:
        assert diff(two_sided(sims),table.p_boot)<1e-8
assert diff(bh(two_sided(D0)),pairs.p_BH)<1e-8
assert diff(bh(two_sided(minus(A0))[1:].ravel()), t4.p_BH_9test.iloc[3:])<1e-8
save(pd.DataFrame(checks,columns=['Tablo','Satır','Geçerli tekrar','En büyük tahmin farkı','Alt sınır farkı','Üst sınır farkı']),'01_yeniden_hesaplama.csv')

# Koenker'in öğrenci tipi Breusch–Pagan istatistiği için yardımcı regresyon.

y=d.GI_change.to_numpy()
games=d.games_T1T2.to_numpy(float)
lx=np.log2(games+1)
z=np.column_stack([np.ones(len(d)),lx,d.age,d.GI1,np.log2(1+d.games_preT1),d.gender.eq('m').fillna(False).astype(float),d.gender.isna(),d.education.eq(2),d.education.eq(3),d.education.eq(4),d.education.isna()])
def bp(e,q):
    sq=e**2
    pred=q@np.linalg.lstsq(q,sq,rcond=None)[0]
    lm=len(sq)*(1-np.var(sq-pred)/np.var(sq))
    return lm,chi2.sf(lm,q.shape[1]-1)
a,t,r=solve(pack(d,['GI_change']))[0]

bp_vals=[bp(y-z@np.linalg.lstsq(z,y,rcond=None)[0],z),
         bp(y-(a-t*np.expm1(-r*games)),np.column_stack([np.ones(len(y)),games,lx]))]
bp_ref=pd.read_csv(O/'06_breusch_pagan.csv')
np.testing.assert_allclose(bp_vals,bp_ref[['LM','LM_p']].values,rtol=1e-6,atol=0)
log("1.000 tekrar, düzeltmeler ve değişen varyans istatistikleri doğrulandı.")

# Dört bağımsız rastgele sayı akışı. Katılımcı seçimi aynı veri setinden yapılır.
more=[block(2500,k) for k in (20261214,20261215,20261216,20261217)]
A,S=[np.concatenate(x) for x in zip(*more)]
D=contrasts(S)
def extended(table,sims,kind):
    out=table.copy()
    lo,hi=np.percentile(sims,[2.5,97.5],axis=0)
    out['GA_alt_10000']=lo.ravel()
    out['GA_ust_10000']=hi.ravel()
    if kind=='age':
        for tag,offset in [('ham',0),('arti1',1)]:
            ps=two_sided(sims,offset)
            out['p_10000_'+tag]=ps.ravel()
            out.loc[out.index[3:],'BH_10000_'+tag]=bh(ps[1:].ravel())
    if kind=='pairs':
        for tag,offset in [('ham',0),('arti1',1)]:
            ps=two_sided(sims,offset)
            out['p_10000_'+tag]=ps.ravel()
            out['BH_10000_'+tag]=bh(ps).ravel()
        out['karar_degisti']=(out.BH_10000_arti1<0.05)!=out['anlamli_BH_0.05']
    return out
save(extended(t4,minus(A),'age'),'02_yas_farklari.csv')
save(extended(t5,S,'skills'),'03_beceriler.csv')
cs=extended(pairs,D,'pairs')
save(cs,'04_beceri_ciftleri.csv')
save(cs.loc[cs.karar_degisti],'05_duyarli_karsilastirmalar.csv')
joint=[]
for j,par in enumerate(param):
    # Üç farkın birlikte sıfır olmasını sınayan yaklaşık Wald testi.
    b=minus(baseA)[1:,j]
    V=np.cov(minus(A)[:,1:,j].T)
    W=b@np.linalg.solve(V,b)
    joint.append([par,W,3,chi2.sf(W,3)])
save(pd.DataFrame(joint,columns=['Parametre','Wald','Serbestlik derecesi','p']),'06_yas_ortak_test.csv')
q=(cs.BH_10000_arti1<.05).groupby(cs.parametre).sum()
log('Anlamlı çift sayıları (I, T, R)', q.reindex(param).to_list())
log('Kararı değişen karşılaştırmalar',int(cs.karar_degisti.sum()))
log('Dosyalar',dest,'Süre (sn)',round(time.time()-tic))
