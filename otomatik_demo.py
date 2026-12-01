"""Elle maske vermeden görüntü analizi ve rota gösterimi."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image

from arazi_analizi import analiz_et, analiz_kaydet, rota_hesapla, RENKLER
from veri import KOK


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--goruntu",type=Path,default=KOK / "ornekler/phoenix_1280.png")
    p.add_argument("--baslangic",type=int,nargs=2,default=(430,160))
    p.add_argument("--bitis",type=int,nargs=2,default=(1170,790))
    p.add_argument("--cikti",type=Path,default=KOK / "sonuclar/otomatik_demo")
    a = p.parse_args()
    with Image.open(a.goruntu) as im:
        resim = im.convert("RGB")
    analiz = analiz_et(resim,cihaz="cpu",ilerleme=lambda i,n:print(f"Arazi analizi {i}/{n}",flush=True))
    maske,maliyet,bilgi = analiz_kaydet(analiz,a.cikti)
    sonuc,maske,maliyet = rota_hesapla(analiz,tuple(a.baslangic),tuple(a.bitis))
    sonuc = {**bilgi,**sonuc}
    if sonuc['durum']=='rota_hazir':
        mesaj = f"Rota: {sonuc['uzunluk_piksel']:.1f} piksel · maliyet {sonuc['arazi_maliyeti']:.1f}"
    else:
        mesaj = sonuc['aciklama']
    (a.cikti/"sonuc.json").write_text(json.dumps(sonuc,ensure_ascii=False,indent=2),encoding="utf-8")
    fig,axes = plt.subplots(1,3,figsize=(16,6.6))
    axes[0].imshow(resim)
    axes[0].set_title("1  Kaynak görüntü")
    axes[1].imshow(RENKLER[analiz.etiketler])
    axes[1].set_title("2  Modelin arazi tahmini")
    axes[2].imshow(resim)
    rgba=np.zeros((*maske.shape,4))
    rgba[~maske]=[.88,.20,.30,.40]
    rgba[maske]=[.18,.75,.55,.14]
    axes[2].imshow(rgba)
    if sonuc['rota']:
        xy=np.asarray(sonuc['rota'])
        axes[2].plot(xy[:,0],xy[:,1],color="#ffeb00",linewidth=2)
    for ad,n,renk in [("A",a.baslangic,"#34d399"),("B",a.bitis,"#38bdf8")]:
        axes[2].scatter(*n,c=renk,s=55,edgecolors="white",zorder=5)
        axes[2].annotate(ad,n,xytext=(7,7),textcoords="offset points",color="white",weight="bold",
                         bbox={"facecolor":"#503245","edgecolor":"none","pad":2})
    axes[2].set_title("3  Otomatik geçiş uygunluğu ve rota")
    for ax in axes:ax.axis("off")
    fig.suptitle("Engel çizmeden otomatik arazi analizi",fontsize=18,weight="bold")
    fig.text(.5,.14,mesaj,ha="center",fontsize=11,color="#503245")
    fig.legend(handles=[patches.Patch(color="#e14b84",label="Bina"),patches.Patch(color="#9daec2",label="Sert zemin / yol"),
                        patches.Patch(color="#418fe1",label="Su"),patches.Patch(color="#9bd076",label="Çimen / otsu örtü"),
                        patches.Patch(color="#38895b",label="Ağaç")],loc="lower center",bbox_to_anchor=(.5,.07),ncol=5,frameon=False)
    fig.text(.5,.025,"Maskeyi model tahmininden program çıkardı. Haricî veya elle çizilmiş maske kullanılmadı. Tahminler gerçek geçiş garantisi değildir.",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.20,1,.92))
    fig.savefig(a.cikti/"otomatik_analiz_ve_rota.png",dpi=170,facecolor="white")
    plt.close(fig)
    print(mesaj,flush=True)


if __name__ == "__main__":
    main()
