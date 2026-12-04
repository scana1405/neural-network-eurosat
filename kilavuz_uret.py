"""Dino_Atlas_Gosterim_Kilavuzu.pdf dosyasını yeniden üretir (2 sayfa, A4).

Kullanım:  .\\.venv\\Scripts\\python.exe kilavuz_uret.py
Gereken:   reportlab (pip install reportlab) ve Windows Arial yazı tipi.
Şekiller projedeki sonuç dosyalarından alınır; arayüz değişince yalnızca bu
dosyadaki METİN bölümü güncellenip betik yeniden çalıştırılır.
"""
import argparse
from pathlib import Path

from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, PageBreak, KeepTogether

KOK = Path(__file__).resolve().parent
FONTLAR = Path("C:/Windows/Fonts")
PEMBE, METIN, SOLUK, ALTBANT = HexColor("#b92967"), HexColor("#503245"), HexColor("#775a6b"), HexColor("#FFF4F8")
SEKILLER = {"sehir": KOK / "sonuclar/otomatik_demo/otomatik_analiz_ve_rota.png",
            "su": KOK / "sonuclar/otomatik_su_engeli/otomatik_analiz_ve_rota.png"}

# ---------------------------------------------------------------- METİN
SAYFALAR = [
    {"baslik": "Dino Atlas ile gösterim",
     "alt": "Hocanın önünde 4 dakikalık kullanım akışı · Tek geçiş kararı",
     "bolumler": [
        ("Başlamadan önce",
         "Proje klasöründeki BASLAT.cmd dosyasına çift tıkla. Başka bilgisayarda ZIP’i çıkarıp README kurulumunu "
         "tamamla ve BASLAT.cmd ile aç. Görüntü analizi hazır mesajını bekle. Sağ panel sığmazsa panel üzerinde "
         "kaydır. Sonraki gösterim internet veya tam veri seti istemez."),
        ("1. Araziyi nasıl değerlendirdiğini göster",
         "Rota örneği menüsünden Şehir haritası seç. Görüntü görünümü yalnızca özgün fotoğrafı, Arazi görünümü "
         "renkli sınıfları, Geçiş görünümü kırmızı kapalı ve yeşil geçilebilir bölgeleri gösterir. Engel çizme. "
         "Bina pembe, su mavi, ağaç koyu yeşil, çimen açık yeşil, yol gridir."),
        ("2. Engel eklemeden rota bul",
         "A x=430, A y=160, B x=1170, B y=790. Rotayı keşfet seç. Sarı rota yaklaşık 1232,9 piksel; elle eklenen "
         "engel 0 piksel olmalı. Yol ve uygun açık arazi aynı geçiş kuralıyla kullanılır."),
        ("sekil", "sehir"),
        ("not", "Söyle: “Model görüntüden arazi sınıflarını tahmin ediyor. Program kapalı bölgeleri çıkarıyor; A* "
                "uygun alanlarda en düşük arazi maliyetli rotayı arıyor.”"),
        ("3. Binaya hedef vererek reddettir",
         "A’yı koru. B x=600, B y=400 yaz ve Rotayı keşfet seç. “Bina tahmini; geçiş kapalı” gerekçesiyle rota "
         "çizilmez. Binanın üzerine elle engel koymana gerek yoktur."),
     ]},
    {"baslik": "Açık arazi, su ve CNN",
     "alt": "Üç kısa örnekle programın davranışını anlat",
     "bolumler": [
        ("4. Parkta açık araziden geçiş",
         "Örnek görüntü menüsünden Park alanı seç. Analizi bekle, Rotayı keşfet seç. Hazır A=(900,600), "
         "B=(1000,600) yaklaşık 106,6 piksel rota üretir. Bu örnekte rotanın tüm pikselleri çimen tahminidir. "
         "Program yalnızca asfaltla sınırlı değildir."),
        ("5. Su hedefini otomatik reddettir",
         "Örnek menüsünden Su kıyısı seç. Analizi bekle ve Rotayı keşfet seç. A=(1000,1000) yol, B=(700,100) "
         "su tahminidir; B kapalı olduğu için rota oluşturulmaz."),
        ("sekil", "su"),
        ("6. Dersin CNN sonucunu göster",
         "Rastgele EuroSAT seç. CNN sınıfı gelir ve tahmini engeller otomatik hesaplanır. Görüntü sekmesi yalnızca "
         "özgün fotoğrafı gösterir; kırmızı engelleri görmek için Geçiş sekmesine geç. A/B önerisi açık bileşendedir; "
         "Rotayı keşfet seç. Engel çiz eksik engeli tek piksellik fırçayla ekler; Engeli sil yalnızca elle çizileni "
         "kaldırır, otomatik kırmızıyı açmaz. %97,15 yalnızca CNN sınıflandırma doğruluğudur; yapı ayırıcının ölçümü "
         "yalnızca küçük, uzman onaysız görsel referanslara dayanır. Bazı koyu çatılar kaçırılabilir."),
        ("Doğru kapsamı anlat",
         "X sağa, Y aşağı artar; koordinatlar özgün görüntü pikselidir. Arayüzde kaydetme düğmesi yoktur; "
         "gösterim ekranda yapılır."),
        ("not", "Hocaya: “EuroSAT CNN görüntüye tek sınıf veriyor. Piksel analizi için hazır OpenEarthMap U-Net "
                "modelini entegre ettik; bu modeli biz eğitmedik. %97,15 bu segmentasyonun başarısı değil. Mesafe "
                "piksel; görüntü tahmini çit, eğim, özel mülk ve gerçek erişim bilgisini garanti etmiyor.”"),
     ]},
]
# ----------------------------------------------------------------------


def _fontlar():
    for ad, dosya in [("Arial", "arial.ttf"), ("Arial-Bold", "arialbd.ttf")]:
        yol = FONTLAR / dosya
        if not yol.exists():
            raise SystemExit(f"Yazı tipi bulunamadı: {yol}. Türkçe karakter için Arial gerekir.")
        pdfmetrics.registerFont(TTFont(ad, str(yol)))


def _stiller():
    return {"baslik": ParagraphStyle("baslik", fontName="Arial-Bold", fontSize=25, leading=30, textColor=PEMBE, spaceAfter=7),
            "alt": ParagraphStyle("alt", fontName="Arial", fontSize=11, leading=14, textColor=SOLUK, spaceAfter=13),
            "h": ParagraphStyle("h", fontName="Arial-Bold", fontSize=13, leading=16, textColor=METIN, spaceBefore=6, spaceAfter=6.5),
            "p": ParagraphStyle("p", fontName="Arial", fontSize=10.5, leading=15.5, textColor=METIN, spaceAfter=6),
            "not": ParagraphStyle("not", fontName="Arial", fontSize=9, leading=13, textColor=SOLUK, spaceAfter=6)}


def _alt_bilgi(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(ALTBANT)
    canvas.rect(0, 0, A4[0], 25, stroke=0, fill=1)
    canvas.setFillColor(SOLUK)
    canvas.setFont("Arial", 8)
    canvas.drawString(50, 13.2, "Dino Atlas · Gösterim kartı")
    canvas.drawRightString(A4[0] - 50, 13.2, str(doc.page))
    canvas.restoreState()


def uret(hedef):
    _fontlar()
    st = _stiller()
    doc = SimpleDocTemplate(str(hedef), pagesize=A4, leftMargin=56, rightMargin=56, topMargin=34, bottomMargin=40,
                            title="Dino Atlas Gösterim Kılavuzu", author="Dino Atlas", subject="Gösterim kartı")
    akis = []
    for i, sayfa in enumerate(SAYFALAR):
        if i:
            akis.append(PageBreak())
        akis += [Paragraph(sayfa["baslik"], st["baslik"]), Paragraph(sayfa["alt"], st["alt"])]
        for anahtar, deger in sayfa["bolumler"]:
            if anahtar == "sekil":
                yol = SEKILLER[deger]
                with Image.open(yol) as im:
                    w, h = im.size
                genislik = 475
                akis += [Spacer(1, 3), RLImage(str(yol), width=genislik, height=genislik * h / w), Spacer(1, 3)]
            elif anahtar == "not":
                akis.append(Paragraph(deger, st["not"]))
            else:
                akis.append(KeepTogether([Paragraph(anahtar, st["h"]), Paragraph(deger, st["p"])]))
    doc.build(akis, onFirstPage=_alt_bilgi, onLaterPages=_alt_bilgi)
    return hedef


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cikti", type=Path, default=KOK / "Dino_Atlas_Gosterim_Kilavuzu.pdf")
    print("Yazıldı:", uret(p.parse_args().cikti))
