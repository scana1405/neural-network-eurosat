"""EuroSAT'ta CAM/RGB otomatik engel tahmini ve aynı maskede A* gösterimi."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from cikarim import modeli_yukle,tahmin_et
from eurosat_analizi import analiz_et,analiz_kaydet,nokta_oner,rota_hesapla
from veri import KOK


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--goruntu',type=Path,default=KOK/'ornekler/cnn/River_455.jpg')
    p.add_argument('--baslangic',type=int,nargs=2)
    p.add_argument('--bitis',type=int,nargs=2)
    p.add_argument('--cikti',type=Path,default=KOK/'sonuclar/eurosat_otomatik/demo')
    a=p.parse_args()
    if bool(a.baslangic)!=bool(a.bitis):p.error('Başlangıç ve bitiş birlikte verilmelidir.')
    with Image.open(a.goruntu) as im:resim=im.convert('RGB')
    model,kayit,cihaz=modeli_yukle(KOK/'sonuclar/cnn/en_iyi_model.pt','cpu')
    analiz=analiz_et(resim,model,kayit,cihaz);analiz_kaydet(analiz,a.cikti)
    pair=(tuple(a.baslangic),tuple(a.bitis)) if a.baslangic else nokta_oner(~analiz.engel)
    sonuc={'durum':'rota_yok','rota':[],'aciklama':'Açık alan bulunamadı.'}
    if pair:sonuc,_=rota_hesapla(analiz,*pair)
    sonuc['cnn_tahminleri']=tahmin_et(resim,model,kayit,cihaz)
    sonuc['nokta_secimi']='Kullanıcı koordinatları' if a.baslangic else 'En büyük açık bileşende iki uzak nokta'
    (a.cikti/'sonuc.json').write_text(json.dumps(sonuc,ensure_ascii=False,indent=2),encoding='utf-8')
    fig,ax=plt.subplots(1,3,figsize=(12,4.8))
    for t in ax:t.imshow(resim,interpolation='nearest');t.axis('off')
    rgba=np.zeros((64,64,4));rgba[analiz.engel]=[.92,.05,.12,.55]
    ax[1].imshow(rgba,interpolation='nearest');ax[2].imshow(rgba,interpolation='nearest')
    if sonuc['rota']:
        xy=np.array(sonuc['rota']);ax[2].plot(xy[:,0],xy[:,1],color='#ffeb00',lw=2)
    if pair:
        for ad,n,c in [('A',pair[0],'#34d399'),('B',pair[1],'#38bdf8')]:
            ax[2].scatter(*n,c=c,s=45,edgecolors='black');ax[2].annotate(ad,n,xytext=(4,4),textcoords='offset points',color='white')
    for t,title in zip(ax,['Kaynak EuroSAT · 64×64','Kırmızı: otomatik engel tahmini','Aynı maskede A* rotası']):t.set_title(title,fontsize=11)
    fig.suptitle('EuroSAT · CNN CAM + renk/doku geçiş analizi',fontsize=15,weight='bold')
    fig.text(.5,.08,sonuc['aciklama'],ha='center',fontsize=9)
    fig.text(.5,.025,'Deneysel tahmin; piksel doğruluğu ölçülmedi. Görüntü büyütülür, yeni ayrıntı üretilmez.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.14,1,.92));fig.savefig(a.cikti/'eurosat_engel_ve_rota.png',dpi=150);plt.close(fig)
    print(sonuc['durum']+': '+sonuc['aciklama'])


if __name__=='__main__':main()
