"""v1 ve v2 engel maskelerini kısmi yapı/açık zemin referanslarında karşılaştırır.

Kısıtlı, asistanın görsel işaretlemesine dayanan ön doğrulamadır. Tam görüntü
veya gerçek erişim doğruluğu olarak sunulamaz. Dış uzman onayı yoktur.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from cikarim import modeli_yukle
from eurosat_analizi import analiz_et,sinif_kaniti,rgb_doku_haritasi
from engel_degerlendir import maske_metrikleri,sayilardan_metrikler

KOK=Path(__file__).resolve().parent


def main():
    kaynak=KOK/'ornekler/yapi_referanslari/referanslar.json'
    info=json.loads(kaynak.read_text(encoding='utf-8'))
    model,kayit,cihaz=modeli_yukle(KOK/'sonuclar/cnn/en_iyi_model.pt','cpu')
    rows=[];gorseller=[]
    for row in info['goruntuler']:
        with Image.open(kaynak.parent/row['goruntu']) as im:resim=im.convert('RGB')
        ref=np.asarray(Image.open(kaynak.parent/row['maske']))
        yerel,genel=sinif_kaniti(resim,model,kayit,cihaz)
        eski,*_=rgb_doku_haritasi(resim,yerel,genel)
        yeni=analiz_et(resim,model,kayit,cihaz).engel
        name=Path(row['goruntu']).name
        rows.append({'goruntu':name,'bolme':row['bolme'],'v1':maske_metrikleri(eski,ref),'v2':maske_metrikleri(yeni,ref),
                     'v1_tum_goruntu_engel_yuzde':float(100*eski.mean()),'v2_tum_goruntu_engel_yuzde':float(100*yeni.mean())})
        if name in ['Industrial_173.jpg','Industrial_2111.jpg','Industrial_625.jpg','Industrial_1430.jpg']:
            gorseller.append((name,row['bolme'],resim,eski,yeni))
    val=[r for r in rows if r['bolme']=='dogrulama'];metrikler={}
    for v in ['v1','v2']:
        total={k:sum(r[v][k] for r in val) for k in ['tp','fp','fn','tn']}
        metrikler[v]=sayilardan_metrikler(**total)
    out={'referans_niteligi':info['referans_niteligi'],'kapsam':info['kapsam'],
         'egitim_goruntu_sayisi':4,'dogrulama_goruntu_sayisi':len(val),'dogrulama':metrikler,'goruntuler':rows,
         'not':'Sadece işaretlenmiş yapı/açık zemin iç piksellerindeki ön karşılaştırma. 128 etiketsiz pikseller dışarıda. Piksel komşuluğu nedeniyle bağımsız örnek sayısı piksel sayısı değildir. Parametre/model seçimi sırasında kullanılan doğrulama seti, bağımsız nihai test değildir.'}
    hedef=KOK/'sonuclar/sanayi_iyilestirme';hedef.mkdir(exist_ok=True)
    (hedef/'karsilastirma.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    fig,axs=plt.subplots(len(gorseller),3,figsize=(11,13))
    for ax,(name,split,resim,eski,yeni) in zip(axs,gorseller):
        for t in ax:t.imshow(resim,interpolation='nearest');t.axis('off')
        ax[0].set_title(name+' · '+split,fontsize=10)
        for t,m,label in zip(ax[1:],[eski,yeni],['Önce','Sonra']):
            ov=np.zeros((64,64,4));ov[m]=[.94,.05,.12,.52];t.imshow(ov,interpolation='nearest');t.set_title(label+f' · kapalı alan %{100*m.mean():.0f}',fontsize=10)
    fig.suptitle('Sanayi görüntülerinde yanlış kırmızıları azaltma',fontsize=17,weight='bold')
    fig.text(.5,.018,'Yeni ayırıcı kısmi görsel referanslarla eğitildi. Gri çatılarda eksik tahminler sürüyor; genel başarı oranı değildir.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.96));fig.savefig(hedef/'once_sonra.png',dpi=140);plt.close(fig)
    for name,split,resim,eski,yeni in gorseller:
        if name not in ['Industrial_173.jpg','Industrial_1430.jpg']:continue
        fig,ax=plt.subplots(1,3,figsize=(11,4.5))
        for t in ax:t.imshow(resim,interpolation='nearest');t.axis('off')
        for t,m,label in zip(ax[1:],[eski,yeni],['Önce','Sonra']):
            ov=np.zeros((64,64,4));ov[m]=[.94,.05,.12,.52];t.imshow(ov,interpolation='nearest');t.set_title(label+f' · kapalı alan %{100*m.mean():.0f}')
        ax[0].set_title('Kaynak · 64×64');fig.suptitle(name+' · '+split,fontsize=16,weight='bold')
        note='Bu görüntü eğitimde kullanıldı; genel başarı ölçümü değildir.' if split=='egitim' else 'Gri çatılarda eksik tahminler devam ediyor; ön doğrulama örneği.'
        fig.text(.5,.03,note,ha='center',fontsize=10)
        fig.tight_layout(rect=(0,.09,1,.92));fig.savefig(hedef/('ilk_ornek.png' if split=='egitim' else 'zor_ornek.png'),dpi=140);plt.close(fig)
    print(json.dumps(metrikler,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
