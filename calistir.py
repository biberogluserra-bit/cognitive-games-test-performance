"""Çalıştırma: python calistir.py [--hizli]. İnternet erişimi gerekmez."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from veri_indir import prepare

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hizli", action="store_true",
                        help="01, 08 ve 09 ile ana sonuçları yeniden hesapla")
    args = parser.parse_args()
    prepare(check_only=True)
    env = dict(os.environ, OSMAN_BASE=str(HERE), MPLBACKEND="Agg",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_NUM_THREADS="2", LOKY_MAX_CPU_COUNT="4", PYTHONUTF8="1")
    scripts = [
        "01_veri_kontrol.py", "02_analiz.py", "03_ek_analiz.py",
        "04_makale_replikasyon.py", "05_bagimsiz_kontrol.py",
        "06_ek_analiz.py", "07_tekrar_kontrolu.py",
        "08_ek_kontrol.py", "09_sonuc_dogrulama.py"
    ]
    for step, script in enumerate(scripts, 1):
        if args.hizli and step not in {1, 8, 9}:
            continue
        print(f"\n>>> {script}", flush=True)
        subprocess.run([sys.executable, "-X", "utf8", "-u", str(HERE / script)],
                       cwd=HERE, env=env, check=True)
    print("Tamamlandı.", HERE / "outputs")


if __name__ == "__main__":
    main()

