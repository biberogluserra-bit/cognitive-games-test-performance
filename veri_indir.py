"""Osman ve ark. (2023) verisini OSF'den indirir ve dosya özetini doğrular."""
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen
import argparse
import shutil

URL = 'https://osf.io/download/yzax7/'
EXPECTED = '27f69bf725d7e6b8d053a3afce236abce6d3c7766b38d67d0059d13e5882347b'
TARGET = Path(__file__).resolve().parent / 'data' / 'raw' / 'osman.csv'


def digest(path):
    h = sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 128), b''):
            h.update(chunk)
    return h.hexdigest()


def prepare(check_only=False):
    if TARGET.exists():
        if digest(TARGET) != EXPECTED:
            raise SystemExit('Mevcut dosyanın SHA-256 değeri farklı. Üzerine yazılmadı. '
                             'Veri sürümünü veya satır sonlarını kontrol edin.')
        print('Dosya doğrulandı.', TARGET)
        return
    if check_only:
        raise SystemExit('Veri eksik. Önce python veri_indir.py komutunu çalıştırın.')
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile(dir=TARGET.parent, delete=False) as out:
            tmp = Path(out.name)
            with urlopen(Request(URL, headers={'User-Agent': 'CognitiveGamesResearch/1.0'}),
                         timeout=100) as response:
                shutil.copyfileobj(response, out)
        if digest(tmp) != EXPECTED:
            raise SystemExit('İndirilen içerik beklenen veri sürümüyle eşleşmedi. '
                             'OSF proje sayfasını kontrol edin. Dosya kaydedilmedi.')
        if TARGET.exists():
            raise SystemExit('Hedef zaten var. Üzerine yazılmadı.')
        tmp.rename(TARGET)
        print('Veri indirildi ve SHA-256 doğrulandı.', TARGET)
    except OSError as err:
        raise SystemExit(f'İndirme tamamlanamadı ({err}). {URL} adresinden CSV dosyasını '
                         f'şuraya kaydedin ve yeniden çalıştırın: {TARGET}') from err
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kontrol', action='store_true', help='İndirmeden mevcut veriyi kontrol et')
    prepare(parser.parse_args().kontrol)

