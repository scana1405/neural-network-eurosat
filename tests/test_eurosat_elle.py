import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from arayuz import Uygulama
from veri import KOK
from rota import elle_rota_hesapla, engel_boya
from eurosat_analizi import EuroSATAnalizi


def uygulama():
    # Tk penceresi oluşturmadan gerçek arayüz geri çağrılarını sınar.
    u=object.__new__(Uygulama)
    u.busy=False;u.resim=Image.new('RGB',(64,64));u.analiz=None
    u.ek_engel=np.zeros((64,64),bool);u.dis_maske=None;u.maske=~u.ek_engel
    u.ek_gecit=np.zeros_like(u.ek_engel);u.eurosat_analiz=None
    u._alan=(0,0,640,640);u._son_firca=None
    u.mod=Mock();u.mod.get.return_value='engel'
    u.gorunum=Mock();u.gorunum.get.return_value='Geçiş'
    for ad in ['mask_aciklama','nokta_metni','durum','boyut_etiketi','tahmin']:
        setattr(u,ad,Mock())
    u.noktalar=[Mock() for _ in range(4)]
    u._ciz=Mock();u._gecersiz_kil=Mock()
    return u


class EuroSATElleRotaTestleri(unittest.TestCase):
    def test_bos_maskede_rota_otomatik_tahmin_olarak_sunulmaz(self):
        s,m=elle_rota_hesapla(np.zeros((64,64),bool),(5,8),(58,55))
        self.assertEqual(s['durum'],'rota_hazir');self.assertTrue(m.all())
        self.assertFalse(s['otomatik_engel_tespiti']);self.assertEqual(s['elle_engel_pikseli'],0)

    def test_hizli_firca_kesintisiz_duvar_cizer(self):
        e=np.zeros((64,64),bool)
        engel_boya(e,(31,63),onceki=(31,0))
        self.assertTrue(e[:,31].all())
        s,_=elle_rota_hesapla(e,(5,8),(58,55))
        self.assertEqual(s['durum'],'rota_yok');self.assertEqual(s['rota'],[])

    def test_gecidi_kullanarak_engeli_dolasir(self):
        e=np.zeros((64,64),bool)
        engel_boya(e,(31,25),onceki=(31,0))
        engel_boya(e,(31,63),onceki=(31,39))
        s,m=elle_rota_hesapla(e,(5,8),(58,8))
        self.assertEqual(s['durum'],'rota_hazir')
        self.assertGreater(s['uzunluk_piksel'],53)
        self.assertTrue(all(m[y,x] for x,y in s['rota']))

    def test_silgi_duvarda_gecit_acar(self):
        e=np.zeros((64,64),bool);engel_boya(e,(31,63),onceki=(31,0))
        engel_boya(e,(31,32),sil=True)
        s,m=elle_rota_hesapla(e,(5,8),(58,55))
        self.assertEqual(s['durum'],'rota_hazir');self.assertTrue(m[32,31])

    def test_engel_uzerindeki_hedef_reddedilir(self):
        e=np.zeros((64,64),bool);engel_boya(e,(58,55))
        s,_=elle_rota_hesapla(e,(5,8),(58,55))
        self.assertEqual(s['durum'],'nokta_kapali');self.assertEqual(s['rota'],[])

    def test_dis_kisit_elle_cizilen_engeli_acamaz(self):
        e=np.zeros((64,64),bool);e[55,58]=True
        s,m=elle_rota_hesapla(e,(5,8),(58,55),np.ones((64,64),bool))
        self.assertFalse(m[55,58]);self.assertEqual(s['durum'],'nokta_kapali')

    def test_arayuzde_eurosat_analizsiz_cizilip_silinebilir(self):
        u=uygulama();event=SimpleNamespace(x=315,y=325)
        u.eurosat_analiz=EuroSATAnalizi(np.zeros((64,64),bool),np.zeros((64,64),np.uint8),np.zeros((64,64)),np.ones((64,64)),{})
        u._tikla(event)
        self.assertTrue(u.ek_engel[32,31]);self.assertFalse(u.maske[32,31])
        u.mod.get.return_value='sil';u._tikla(event)
        self.assertFalse(u.ek_engel[32,31]);self.assertTrue(u.maske[32,31])

    def test_goruntu_degisiminde_otomatik_analiz_beklenir(self):
        u=uygulama();u.ek_engel[:]=True
        u._gorseli_sifirla((5,8,58,55))
        self.assertFalse(u.maske.any());self.assertFalse(u.ek_engel.any())
        u.resim=Image.new('RGB',(256,256));u._gorseli_sifirla((5,8,250,250))
        self.assertFalse(u.maske.any());self.assertIsNone(u.analiz)

    def test_engel_cizme_eurosatta_tek_piksel(self):
        u=uygulama();u.eurosat_analiz=EuroSATAnalizi(np.zeros((64,64),bool),np.zeros((64,64),np.uint8),np.zeros((64,64)),np.ones((64,64)),{})
        u._tikla(SimpleNamespace(x=315,y=325))
        self.assertEqual(int(u.ek_engel.sum()),1);self.assertTrue(u.ek_engel[32,31])

    def test_goruntu_sekmesi_yalnizca_ozgun_fotografi_gosterir(self):
        u=uygulama();del u._ciz
        u.resim=Image.open(KOK/'ornekler/eurosat_rastgele/Industrial_1430.jpg').convert('RGB')
        e=np.zeros((64,64),bool);e[20:30,20:30]=True
        u.eurosat_analiz=EuroSATAnalizi(e,np.zeros((64,64),np.uint8),np.zeros((64,64)),np.ones((64,64)),{})
        u.maske=~e;u.ek_engel[40,40]=True;u.yol=None
        u._noktalari_al=Mock(side_effect=ValueError)   # A/B işaretlerini bu karşılaştırmanın dışında tut
        u.canvas=Mock();u.canvas.winfo_width.return_value=640;u.canvas.winfo_height.return_value=640
        u.gorunum=Mock()
        with patch('arayuz.ImageTk.PhotoImage'):
            u.gorunum.get.return_value='Görüntü';u._ciz();goruntu=np.asarray(u.affiche)
            u.gorunum.get.return_value='Geçiş';u._ciz();gecis=np.asarray(u.affiche)
        ox,oy,vw,vh=u._alan
        ozgun=np.asarray(u.resim.resize((vw,vh),Image.Resampling.NEAREST))
        np.testing.assert_array_equal(goruntu,ozgun)
        self.assertFalse(np.array_equal(gecis,ozgun))

    def test_engel_araci_secilince_gecis_sekmesine_gecer_tiklamada_degismez(self):
        u=uygulama();u.gorunum=Mock();u.gorunum.get.return_value='Görüntü'
        u.eurosat_analiz=EuroSATAnalizi(np.zeros((64,64),bool),np.zeros((64,64),np.uint8),np.zeros((64,64)),np.ones((64,64)),{})
        u._tikla(SimpleNamespace(x=315,y=325));u.gorunum.set.assert_not_called()   # tıklama görünümü değiştirmez
        for mod in ['engel','sil']:
            u.gorunum.reset_mock();u.mod.get.return_value=mod;u._mod_secildi();u.gorunum.set.assert_called_once_with('Geçiş')
        u.gorunum.reset_mock();u.mod.get.return_value='A';u._mod_secildi();u.gorunum.set.assert_not_called()
        u.gorunum.get.return_value='Arazi';u.mod.get.return_value='engel';u._mod_secildi();u.gorunum.set.assert_not_called()

    def test_kaydet_dugmesi_kaldirildi(self):
        self.assertFalse(hasattr(Uygulama,'_kaydet'));self.assertFalse(hasattr(Uygulama,'_maske_ac'))


if __name__=='__main__':unittest.main()
