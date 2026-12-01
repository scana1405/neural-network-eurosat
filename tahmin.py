"""Tek görüntü için sınıflandırma. Varsayılan model CNN'dir."""
import argparse
import json
from pathlib import Path

from PIL import Image

from cikarim import modeli_yukle, tahmin_et
from veri import KOK


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("goruntu", type=Path)
    p.add_argument("--model", type=Path, default=KOK / "sonuclar/cnn/en_iyi_model.pt")
    p.add_argument("--cihaz", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    p.add_argument("--yeniden-boyutlandir", action="store_true")
    p.add_argument("--cikti", type=Path)
    args = p.parse_args()
    try:
        model, kayit, cihaz = modeli_yukle(args.model, args.cihaz)
        with Image.open(args.goruntu) as resim:
            sonuc = {"goruntu": args.goruntu.name, "orijinal_boyut": list(resim.size),
                     "yeniden_boyutlandirildi": resim.size != (64, 64),
                     "tahminler": tahmin_et(resim, model, kayit, cihaz, args.yeniden_boyutlandir),
                     "not": "Softmax skoru kalibre edilmiş güven veya doğruluk oranı değildir."}
        metin = json.dumps(sonuc, ensure_ascii=False, indent=2)
        print(metin)
        if args.cikti:
            args.cikti.parent.mkdir(parents=True, exist_ok=True)
            args.cikti.write_text(metin, encoding="utf-8")
    except (OSError, ValueError) as exc:
        p.exit(2, f"Hata: {exc}\n")


if __name__ == "__main__":
    main()
