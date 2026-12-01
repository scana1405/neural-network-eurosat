"""OpenEarthMap resmî demo ağırlığını indirir ve SHA256 doğrular."""
import hashlib
from pathlib import Path
import urllib.request

SHA = "a10b97b4b0caeed02aa292e822e702d21f9b99aa0a3d1d759dba57e93cf5f3ea"
KOK = Path(__file__).resolve().parent / "agirliklar/openearthmap"
AD = "oem_effb4.pth"


def main():
    KOK.mkdir(parents=True,exist_ok=True)
    yol = KOK / AD
    if yol.is_file() and hashlib.sha256(yol.read_bytes()).hexdigest() == SHA:
        print("OpenEarthMap modeli hazır, SHA256 doğrulandı.")
        return
    gecici = yol.with_suffix(".part")
    import gdown
    print("OpenEarthMap RGB modeli indiriliyor (yaklaşık 82 MB)...",flush=True)
    gdown.download(id="1j6Os_c4RmiJlJd6EsPTGhJizVlfLeiZv",output=str(gecici),quiet=False)
    if hashlib.sha256(gecici.read_bytes()).hexdigest() != SHA:
        raise ValueError("İndirilen modelin SHA256 özeti uyuşmuyor.")
    gecici.replace(yol)
    print("Model hazır. Kaynak: OpenEarthMap resmî U-Net EfficientNet-B4 demosu, https://open-earth-map.org/code.html")


if __name__ == "__main__":
    main()
