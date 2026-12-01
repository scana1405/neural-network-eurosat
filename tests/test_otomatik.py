import math
import unittest

import networkx as nx
import numpy as np
from PIL import Image

from arazi_analizi import AraziAnalizi, analiz_et, gecis_haritasi, nokta_bilgisi, rota_hesapla
from rota import en_kisa_rota, rota_uzunlugu
from veri import KOK


class GecisKuraliTestleri(unittest.TestCase):
    def setUp(self):
        self.etiket = np.full((30,30),2,dtype=np.uint8)  # çimen
        self.guven = np.ones((30,30),dtype=np.float16)

    def analiz(self):
        return AraziAnalizi(self.etiket,self.guven,{"goruntu_sha256":"test"})

    def test_bina_su_agac_kendi_kendine_kapanir(self):
        for x,cl in [(5,8),(15,6),(25,5)]:self.etiket[15,x]=cl
        m,_=gecis_haritasi(self.analiz())
        self.assertTrue(m[0,0])
        for x in [5,15,25]:self.assertFalse(m[15,x])

    def test_yol_ve_acik_arazi_ayni_kuralla_gecilebilir(self):
        self.etiket[0,:]=4
        m,c=gecis_haritasi(self.analiz())
        self.assertTrue(m[20,20]);self.assertTrue(m[0,20])
        self.assertGreater(c[20,20],c[0,20])

    def test_dusuk_skor_ve_belirsiz_kapanir(self):
        self.guven[0,0]=.49;self.etiket[0,1]=0
        m,_=gecis_haritasi(self.analiz())
        self.assertFalse(m[0,0]);self.assertFalse(m[0,1])
        self.assertIn("belirsiz",nokta_bilgisi(self.analiz(),(0,0),m))

    def test_bina_hedefi_elle_engel_olmadan_reddedilir(self):
        self.etiket[20,20]=8
        s,_,_=rota_hesapla(self.analiz(),(0,0),(20,20))
        self.assertEqual(s['durum'],'nokta_kapali');self.assertFalse(s['rota'])
        self.assertEqual(s['elle_engel_pikseli'],0);self.assertIn('Bina',s['aciklama'])

    def test_beyaz_dis_maske_bina_acamaz(self):
        self.etiket[20,20]=8
        s,m,_=rota_hesapla(self.analiz(),(0,0),(20,20),ek_engel=np.zeros((30,30),bool),dis_maske=np.ones((30,30),bool))
        self.assertFalse(m[20,20]);self.assertEqual(s['durum'],'nokta_kapali')

    def test_yol_yoksa_duz_cizgi_uretilmez(self):
        self.etiket[15,:]=6
        s,_,_=rota_hesapla(self.analiz(),(0,0),(29,29))
        self.assertEqual(s['durum'],'rota_yok');self.assertEqual(s['rota'],[])

    def test_sinir_disi_nokta_acikca_reddedilir(self):
        s,_,_=rota_hesapla(self.analiz(),(-1,0),(5,5))
        self.assertEqual(s['durum'],'nokta_kapali');self.assertIn('dışında',s['aciklama'])

    def test_gecersiz_skor_ve_maske_boyutu(self):
        self.guven[0,0]=np.nan
        with self.assertRaises(ValueError):gecis_haritasi(self.analiz())
        self.guven[0,0]=1
        with self.assertRaises(ValueError):rota_hesapla(self.analiz(),(0,0),(5,5),ek_engel=np.zeros((2,2)))


class MaliyetliRotaTestleri(unittest.TestCase):
    def test_pahali_kisa_yerine_uygun_uzun_yolu_secer(self):
        m=np.ones((3,5),bool);c=np.ones((3,5));c[1,1:4]=20
        yol,skor=en_kisa_rota(m,(0,1),(4,1),4,c)
        self.assertEqual(skor,6);self.assertEqual(rota_uzunlugu(yol),6)
        self.assertNotIn((2,1),yol)

    def test_maliyetli_astar_40_haritada_dijkstra_ile_ayni(self):
        rng=np.random.default_rng(123)
        for i in range(40):
            m=rng.random((6,7))>.20;m[0,0]=m[-1,-1]=True
            c=rng.uniform(1,3,m.shape)
            g=nx.Graph()
            for y,x in np.argwhere(m):g.add_node((int(x),int(y)))
            for x,y in list(g.nodes):
                for dx,dy in [(1,0),(0,1),(1,1),(-1,1)]:
                    nx_,ny=x+dx,y+dy
                    if not (0<=nx_<7 and 0<=ny<6) or not m[ny,nx_]:continue
                    if dx and dy and (not m[y,nx_] or not m[ny,x]):continue
                    g.add_edge((x,y),(nx_,ny),weight=math.hypot(dx,dy)*(c[y,x]+c[ny,nx_])/2)
            if nx.has_path(g,(0,0),(6,5)):
                _,skor=en_kisa_rota(m,(0,0),(6,5),8,c)
                self.assertAlmostEqual(skor,nx.dijkstra_path_length(g,(0,0),(6,5)))
            else:
                with self.assertRaises(ValueError):en_kisa_rota(m,(0,0),(6,5),8,c)

    def test_gecersiz_maliyetler(self):
        for c in [np.zeros((2,2)),np.ones((3,3)),np.full((2,2),np.nan)]:
            with self.assertRaises(ValueError):en_kisa_rota(np.ones((2,2)),(0,0),(1,1),8,c)


class GercekGoruntuSmokeTestleri(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with Image.open(KOK/'ornekler/phoenix_1280.png') as im:cls.sehir=analiz_et(im,cihaz='cpu')
        with Image.open(KOK/'ornekler/su_kiyisi_1280.png') as im:cls.su=analiz_et(im,cihaz='cpu')

    def test_sehirde_gorunen_bina_otomatik_reddedilir(self):
        self.assertEqual(self.sehir.etiketler[400,600],8)
        s,_,_=rota_hesapla(self.sehir,(430,160),(600,400))
        self.assertEqual(s['durum'],'nokta_kapali');self.assertEqual(s['elle_engel_pikseli'],0)

    def test_kahverengi_su_orneginde_bes_nokta_kapali(self):
        m,_=gecis_haritasi(self.su)
        for x,y in [(500,100),(700,100),(1100,100),(200,200),(600,250)]:
            self.assertEqual(self.su.etiketler[y,x],6);self.assertFalse(m[y,x])

    def test_elle_maske_olmadan_sehir_rotasi(self):
        s,m,_=rota_hesapla(self.sehir,(430,160),(1170,790))
        self.assertEqual(s['durum'],'rota_hazir');self.assertEqual(s['elle_engel_pikseli'],0)
        self.assertFalse(s['dis_kisit_kullanildi'])
        self.assertTrue(all(m[y,x] for x,y in s['rota']))

    def test_64_pikselde_sahte_gecis_analizi_yapilmaz(self):
        with self.assertRaises(ValueError):analiz_et(Image.new('RGB',(64,64)))


if __name__=='__main__':unittest.main(verbosity=2)
