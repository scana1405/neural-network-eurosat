import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from arayuz import Uygulama
from cikarim import modeli_yukle,goruntu_hazirla
from model import normalize_et
from eurosat_analizi import EuroSATAnalizi,analiz_et,gecis_haritasi,nokta_oner,rota_hesapla,rgb_doku_haritasi,analiz_kaydet
from engel_degerlendir import maske_metrikleri
from test_eurosat_elle import uygulama
from veri import KOK,SINIFLAR


def bos_analiz():
    return EuroSATAnalizi(np.zeros((64,64),bool),np.zeros((64,64),np.uint8),np.zeros((64,64)),np.ones((64,64)),{'analiz_turu':'eurosat_otomatik','otomatik_engel_tespiti':True})


class OtomatikEuroSATTestleri(unittest.TestCase):
    def test_su_kapanir_acik_tarim_acik_kalir(self):
        for sinif,renk,kapali in [('SeaLake',(30,55,85),True),('AnnualCrop',(160,125,100),False),('Forest',(35,60,63),True)]:
            p=np.zeros((10,64,64),np.float32);g=np.zeros(10,np.float32)
            p[SINIFLAR.index(sinif)]=1;g[SINIFLAR.index(sinif)]=1
            e,*_=rgb_doku_haritasi(Image.new('RGB',(64,64),renk),p,g)
            self.assertEqual(bool(e.all()),kapali)
            if not kapali:self.assertFalse(e.any())

    def test_belirsiz_kanit_kapali_kalir(self):
        p=np.full((10,64,64),.1);g=np.full(10,.1)
        e,*_=rgb_doku_haritasi(Image.new('RGB',(64,64),(120,120,120)),p,g)
        self.assertTrue(e.all())

    def test_otomatik_duvar_rota_urettirmez_silgi_gecit_acar(self):
        a=bos_analiz();a.engel[:,30:33]=True
        s,_=rota_hesapla(a,(5,8),(58,55))
        self.assertEqual(s['durum'],'rota_yok');self.assertEqual(s['rota'],[])
        ac=np.zeros((64,64),bool);ac[30:34,30:33]=True
        s,m=rota_hesapla(a,(5,8),(58,55),ek_gecit=ac)
        self.assertEqual(s['durum'],'rota_hazir');self.assertGreater(s['elle_acilan_piksel'],0)
        self.assertTrue(all(m[y,x] for x,y in s['rota']))

    def test_dis_kisit_elle_acilan_yeri_yeniden_kapatir(self):
        a=bos_analiz();ac=np.ones((64,64),bool);dis=np.ones((64,64),bool);dis[:,32]=False
        s,m=rota_hesapla(a,(5,8),(58,55),ek_gecit=ac,dis_maske=dis)
        self.assertEqual(s['durum'],'rota_yok');self.assertFalse(m[:,32].any())

    def test_engel_ve_sinir_disi_hedef_reddedilir(self):
        a=bos_analiz();a.engel[55,58]=True
        for b in [(58,55),(64,55)]:
            s,_=rota_hesapla(a,(5,8),b);self.assertEqual(s['durum'],'nokta_kapali')

    def test_onerilen_noktalar_engeli_acmaz_ve_baglidir(self):
        a=bos_analiz();a.engel[:,32]=True;once=a.engel.copy()
        pair=nokta_oner(~a.engel);s,m=rota_hesapla(a,*pair)
        self.assertEqual(s['durum'],'rota_hazir');np.testing.assert_array_equal(a.engel,once)
        self.assertIsNone(nokta_oner(np.zeros((64,64),bool)))

    def test_arayuz_silgi_yalnizca_cizilen_engeli_siler(self):
        u=uygulama();u.eurosat_analiz=bos_analiz();u.eurosat_analiz.engel[30:35,30:35]=True
        # Otomatik tahmin üzerinde silgi: tahmin kapalı kalır, mavi geçit izi oluşmaz.
        u.mod.get.return_value='sil';u._tikla(SimpleNamespace(x=315,y=325))
        self.assertFalse(u.maske[32,31]);self.assertFalse(u.ek_gecit.any())
        # Açık alana çizilen engel silgiyle tamamen kalkar.
        u.mod.get.return_value='engel';u._tikla(SimpleNamespace(x=105,y=105))
        self.assertTrue(u.ek_engel[10,10]);self.assertFalse(u.maske[10,10])
        u.mod.get.return_value='sil';u._tikla(SimpleNamespace(x=105,y=105))
        self.assertFalse(u.ek_engel.any());self.assertTrue(u.maske[10,10]);self.assertFalse(u.ek_gecit.any())
        self.assertTrue(u.eurosat_analiz.engel[32,31])

    def test_analiz_beklerken_rota_engellenir(self):
        u=uygulama();u.eurosat_analiz=None;u._hesapla()
        self.assertTrue(u.durum.set.called)

    def test_ayri_maskeler_ve_yontem_kaydi(self):
        a=bos_analiz();a.engel[10:20,10:20]=True
        with tempfile.TemporaryDirectory() as d:
            analiz_kaydet(a,d)
            with Image.open(Path(d)/'otomatik_engeller.png') as im:self.assertEqual(np.asarray(im)[15,15],255)
            self.assertTrue(json.loads((Path(d)/'arazi_analizi.json').read_text())['otomatik_engel_tespiti'])


class ReferansMetrikTestleri(unittest.TestCase):
    def test_etiketsiz_pikseller_hesaba_katilmaz(self):
        p=np.array([[True,False,True],[True,False,False]])
        y=np.array([[255,255,128],[0,0,128]],np.uint8)
        m=maske_metrikleri(p,y)
        self.assertEqual(m['etiketli_piksel'],4);self.assertEqual(m['dogruluk'],.5)
        self.assertAlmostEqual(m['engel_iou'],1/3)

    def test_etiket_yokken_oran_uydurulmaz(self):
        with self.assertRaises(ValueError):maske_metrikleri(np.zeros((64,64)),np.full((64,64),128))


class GercekCNNTestleri(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.model,cls.kayit,cls.cihaz=modeli_yukle(KOK/'sonuclar/cnn/en_iyi_model.pt','cpu')

    def test_cam_ortalamasi_asil_cnn_logitleriyle_eslesir(self):
        im=Image.open(KOK/'ornekler/cnn/River_455.jpg').convert('RGB')
        x=normalize_et(torch.from_numpy(goruntu_hazirla(im)),*self.kayit['istatistik'])
        with torch.inference_mode():
            oz=self.model.ag[:-3](x);son=self.model.ag[-1]
            cam=F.conv2d(oz,son.weight[:,:,None,None],son.bias)
            torch.testing.assert_close(cam.mean((2,3)),self.model(x),rtol=1e-5,atol=1e-5)

    def test_gercek_goruntude_boyut_model_durumu_ve_tekrarlanabilirlik(self):
        im=Image.open(KOK/'ornekler/eurosat_rastgele/River_1995.jpg').convert('RGB')
        once={k:v.clone() for k,v in self.model.state_dict().items()}
        a=analiz_et(im,self.model,self.kayit,self.cihaz);b=analiz_et(im,self.model,self.kayit,self.cihaz)
        self.assertEqual(a.engel.shape,(64,64));self.assertTrue(np.isfinite(a.maliyet).all())
        self.assertTrue((a.maliyet>=1).all());np.testing.assert_array_equal(a.engel,b.engel)
        for k,v in self.model.state_dict().items():torch.testing.assert_close(v,once[k])

    def test_yanlis_boyut_reddedilir(self):
        with self.assertRaises(ValueError):analiz_et(Image.new('RGB',(128,128)),self.model,self.kayit,self.cihaz)


if __name__=='__main__':unittest.main()
