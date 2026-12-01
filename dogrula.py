"""Veri ayrımını ve dört kaydedilmiş modelin test sonuçlarını yeniden doğrular."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

from PIL import Image

import veri
from degerlendir import degerlendir
from model import DENEYLER


def veri_kontrolu():
    bolme = veri.bolmeyi_hazirla()
    beklenen = {"egitim": 21600, "dogrulama": 2700, "test": 2700}
    gorulen = set()
    ozetler = defaultdict(list)
    sayilar = {}
    for parca, sayi in beklenen.items():
        adlar = bolme[parca]
        if len(adlar) != sayi or len(set(adlar)) != sayi or gorulen.intersection(adlar):
            raise ValueError("Bölme sayısı veya dosya yolu tekilliği kontrolü başarısız.")
        gorulen.update(adlar)
        sayilar[parca] = dict(sorted(Counter(ad.split('/')[0] for ad in adlar).items()))
        for ad in adlar:
            yol = veri.VERI_KLASORU / ad
            with Image.open(yol) as im:
                if im.size != (64, 64) or im.mode != "RGB":
                    raise ValueError(f"Görüntü biçimi beklenenden farklı: {ad}")
                ozet = hashlib.sha256(im.tobytes()).hexdigest()
            ozetler[ozet].append({"parca": parca, "dosya": ad})
    tekrarlar = [v for v in ozetler.values() if len(v) > 1]
    capraz = [v for v in tekrarlar if len({x['parca'] for x in v}) > 1]
    return {"goruntu_sayisi": len(gorulen), "sinif_sayilari": sayilar,
            "ayni_dosya_yolu_cakismasi": 0, "ayni_piksel_gruplari": tekrarlar,
            "bolmeler_arasi_ayni_piksel_gruplari": capraz,
            "not": "Tam piksel eşitliği kontrol edildi. Yakın kopya ve coğrafi örtüşme analizi yapılmadı."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cikti", type=Path, default=veri.KOK / "sonuclar/yeniden_dogrulama")
    p.add_argument("--cihaz", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    a = p.parse_args()
    a.cikti.mkdir(parents=True, exist_ok=True)
    print("27.000 görüntü ve bölme kontrol ediliyor...", flush=True)
    denetim = veri_kontrolu()
    (a.cikti / "veri_denetimi.json").write_text(json.dumps(denetim, ensure_ascii=False, indent=2), encoding="utf-8")
    sonuclar = []
    for deney in DENEYLER:
        print(f"Test yeniden çalıştırılıyor: {deney}", flush=True)
        s = degerlendir(deney, a.cikti / deney, a.cihaz)
        rapor = (veri.KOK / "sonuclar" / deney / "test_raporu.txt").read_text(encoding="utf-8")
        eski = float(re.search(r"%([0-9.]+)", rapor).group(1))
        s["orijinal_rapor_yuzde"] = eski
        s["iki_ondalikta_uyusuyor"] = round(100 * s["dogruluk"], 2) == eski
        sonuclar.append(s)
    sonuc = {"veri_kontrolu": denetim, "modeller": sonuclar,
             "tum_sonuclar_uyusuyor": all(s["iki_ondalikta_uyusuyor"] for s in sonuclar)}
    (a.cikti / "ozet.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Bütün eski raporlarla uyum:", sonuc["tum_sonuclar_uyusuyor"], flush=True)
    if not sonuc["tum_sonuclar_uyusuyor"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
