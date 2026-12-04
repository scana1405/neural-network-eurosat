"""Dino Atlas: şeker pembe, dinozorlu yerel harita ve CNN demosu."""
import json
import argparse
from pathlib import Path
import queue
import random
import threading
import tkinter as tk
from tkinter import filedialog

import customtkinter as ctk
import numpy as np
from PIL import Image, ImageDraw, ImageTk

from arayuz_tema import TEMA, goruntu_alani, piksel_noktasi
from cikarim import modeli_yukle, tahmin_et
from rota import maske_yukle, elle_rota_hesapla, engel_boya
from arazi_analizi import analiz_et, gecis_haritasi, nokta_bilgisi, analiz_kaydet, rota_hesapla, RENKLER
from veri import KOK
import eurosat_analizi as eurosat


class Uygulama:
    def __init__(self, root, eurosat_baslat=False, eurosat_ornek=None):
        self.root = root
        ctk.set_appearance_mode("light")
        root.title("Dino Atlas · EuroSAT Otomatik Engeller v2" if eurosat_baslat else "Dino Atlas · Otomatik Arazi Analizi")
        root.geometry("1100x920")
        root.minsize(980, 730)
        root.configure(fg_color=TEMA["zemin"])
        self.model = None
        self.cnn_tahminleri = None
        self.eurosat_analiz = None
        self._nokta_oner = True
        self._son_firca = None
        self.sonuc = None
        self.yol = None
        self.mesajlar = queue.Queue()
        self.busy = False
        self.mod = tk.StringVar(value="A")
        self.durum = tk.StringVar(value="A ve B noktalarını seç. Sonra rotanı keşfet!")
        self.tahmin = tk.StringVar(value="Keşfe hazırız!")
        self.noktalar = [tk.StringVar(value=v) for v in (("5","8","58","55") if eurosat_baslat else ("430", "160", "1170", "790"))]
        self.mask_aciklama = tk.StringVar(value="Otomatik arazi analizi hazırlanıyor…")
        self.boyut_etiketi = tk.StringVar(value="1280 × 1280")
        self._yeniden_cizim = None
        self.stickerlar = {}
        self._alan = (0, 0, 520, 520)
        self.goruntu_yolu = KOK / "ornekler/phoenix_1280.png"
        if eurosat_baslat:
            self.goruntu_yolu = random.choice(sorted((KOK/"ornekler/eurosat_rastgele").glob("*.jpg")))
        if eurosat_ornek is not None:
            if Path(eurosat_ornek).name!=eurosat_ornek:
                raise ValueError('EuroSAT örneğini yalnızca paket içindeki dosya adıyla belirtin.')
            self.goruntu_yolu=KOK/'ornekler/eurosat_rastgele'/eurosat_ornek
        with Image.open(self.goruntu_yolu) as im:
            self.resim = im.convert("RGB")
        self.boyut_etiketi.set(f"{self.resim.width} × {self.resim.height}")
        self.maske = np.zeros((self.resim.height,self.resim.width),dtype=bool)
        self.analiz = None
        self.gorunum = tk.StringVar(value="Görüntü")
        self.nokta_metni = tk.StringVar(value="Bir noktayı seç: program arazi tahminini ve geçiş kararını açıklasın.")
        self.ek_engel = np.zeros(self.maske.shape,dtype=bool)
        self.ek_gecit = np.zeros_like(self.ek_engel)
        self.dis_maske = None
        self._kur()
        self._ciz()
        root.bind("<Return>", lambda event: self._hesapla())
        root.after(100, self._kuyruk)
        root.after(350, self._otomatik_analiz)

    def _yazi(self, master, text=None, *, variable=None, size=14, bold=False, muted=False, **kwargs):
        return ctk.CTkLabel(master, text=text if text is not None else "", textvariable=variable,
                            font=("Segoe UI", size, "bold" if bold else "normal"),
                            text_color=TEMA["ikincil" if muted else "metin"], **kwargs)

    def _dugme(self, master, text, command, primary=False, **kwargs):
        dugme = ctk.CTkButton(master, text=text, command=command, height=42, corner_radius=14,
                             font=("Segoe UI", 13, "bold"),
                             fg_color=TEMA["vurgu"] if primary else TEMA["soluk"],
                             hover_color=TEMA["vurgu_uzeri"] if primary else TEMA["hero"],
                             text_color="white" if primary else TEMA["metin"],
                             text_color_disabled=TEMA["ikincil"], border_width=0, **kwargs)
        dugme._canvas.configure(takefocus=True)
        dugme.bind("<FocusIn>", lambda event: dugme.configure(border_width=2, border_color=TEMA["vurgu"]))
        dugme.bind("<FocusOut>", lambda event: dugme.configure(border_width=0))
        def calistir(event):
            dugme.invoke()
            return "break"
        dugme.bind("<Return>", calistir)
        dugme.bind("<space>", calistir)
        return dugme

    def _sticker(self, master, ad, max_w, max_h):
        anahtar = (ad, max_w, max_h)
        if anahtar not in self.stickerlar:
            with Image.open(KOK / f"assets/dinolar/{ad}.png") as im:
                oran = min(max_w / im.width, max_h / im.height)
                boyut = (max(1, round(im.width * oran)), max(1, round(im.height * oran)))
                self.stickerlar[anahtar] = ctk.CTkImage(light_image=im.copy(), size=boyut)
        resim = self.stickerlar[anahtar]
        return ctk.CTkLabel(master, text="", image=resim, width=resim.cget("size")[0],
                            height=resim.cget("size")[1], fg_color="transparent")

    def _adim(self, master, no, baslik, dino=None):
        satir = ctk.CTkFrame(master, fg_color="transparent")
        satir.pack(fill="x", pady=(0, 10))
        ctk.CTkLabel(satir, text=str(no), width=28, height=28, corner_radius=10,
                     fg_color=TEMA["hero"], text_color=TEMA["vurgu"], font=("Segoe UI", 13, "bold")).pack(side="left")
        self._yazi(satir, baslik, size=16, bold=True).pack(side="left", padx=9)
        if dino:
            self._sticker(satir, dino, 43, 52).pack(side="right", padx=(0, 4))

    def _kur(self):
        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_rowconfigure(1, weight=1)
        hero = ctk.CTkFrame(self.root, fg_color=TEMA["hero"], corner_radius=26, border_width=1, border_color=TEMA["kenar"])
        hero.grid(row=0, column=0, sticky="ew", padx=24, pady=(20, 16))
        hero.grid_columnconfigure(0, weight=1)
        baslik = ctk.CTkFrame(hero, fg_color="transparent")
        baslik.grid(row=0, column=0, sticky="w", padx=26, pady=18)
        self._yazi(baslik, "MİNİK KAŞİFLERİN HARİTA ATÖLYESİ", size=11, bold=True, muted=True).pack(anchor="w")
        marka = ctk.CTkFrame(baslik, fg_color="transparent")
        marka.pack(anchor="w", pady=(1, 1))
        self._sticker(marka, "mavi", 83, 54).pack(side="left", padx=(0, 10))
        ctk.CTkLabel(marka, text="Dino Atlas", font=("Arial Rounded MT Bold", 35), text_color=TEMA["vurgu"]).pack(side="left")
        self._yazi(baslik, "Bir nokta seç, bir rota keşfet.", size=17).pack(anchor="w")
        self._yazi(baslik, "Araziyi tanı · Geçişi değerlendir · Rotanı bul", size=12, muted=True).pack(anchor="w", pady=(6, 0))
        # Ayrı şeffaf karakterler arayüzün farklı bölümlerine eşlik eder.
        self._sticker(hero, "yesil", 125, 128).grid(row=0, column=1, padx=(15, 29), pady=11)

        govde = ctk.CTkFrame(self.root, fg_color="transparent")
        govde.grid(row=1, column=0, sticky="nsew", padx=24)
        govde.grid_columnconfigure(0, weight=1)
        govde.grid_columnconfigure(1, minsize=350)
        govde.grid_rowconfigure(0, weight=1)
        sol = ctk.CTkFrame(govde, fg_color=TEMA["kart"], corner_radius=24,
                           border_width=1, border_color=TEMA["kenar"])
        sol.grid(row=0, column=0, sticky="nsew", padx=(0, 18))
        sol.grid_columnconfigure(0, weight=1)
        sol.grid_rowconfigure(2, weight=1)
        ust = ctk.CTkFrame(sol, fg_color="transparent")
        ust.grid(row=0, column=0, sticky="ew", padx=20, pady=(14, 9))
        self._sticker(ust, "mint", 53, 53).pack(side="left", padx=(0, 8))
        self._yazi(ust, "Keşif haritası", size=19, bold=True).pack(side="left")
        ctk.CTkLabel(ust, textvariable=self.boyut_etiketi, height=27, corner_radius=10,
                     fg_color=TEMA["nane"], text_color="#245D48", font=("Segoe UI", 11, "bold")).pack(side="right", ipadx=9)
        gorunumler = ctk.CTkSegmentedButton(sol,values=["Görüntü","Arazi","Geçiş"],variable=self.gorunum,
            command=lambda value:self._ciz(),height=30,corner_radius=10,
            fg_color=TEMA["soluk"],selected_color="#F1B6D0",selected_hover_color="#E9A2C2",
            unselected_color=TEMA["soluk"],unselected_hover_color=TEMA["hero"],
            text_color=TEMA["metin"],font=("Segoe UI",12))
        gorunumler.grid(row=1,column=0,sticky="ew",padx=20,pady=(0,7))
        cerceve = ctk.CTkFrame(sol, fg_color=TEMA["soluk"], corner_radius=16)
        cerceve.grid(row=2, column=0, sticky="nsew", padx=16)
        cerceve.grid_rowconfigure(0, weight=1)
        cerceve.grid_columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(cerceve, width=520, height=460, bg=TEMA["soluk"],
                                highlightthickness=0, cursor="crosshair", takefocus=True)
        self.canvas.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)
        self.canvas.bind("<Button-1>", self._tikla)
        self.canvas.bind("<B1-Motion>", self._surukle)
        self.canvas.bind("<Configure>", self._boyut_degisti)
        alt = ctk.CTkFrame(sol, fg_color="transparent")
        alt.grid(row=3, column=0, sticky="ew", padx=20, pady=(10, 0))
        for ad, renk in [("A  Başlangıç", TEMA["nane"]), ("B  Varış", TEMA["lila"]), ("Sarı çizgi: rota", "#FFF4CB")]:
            ctk.CTkLabel(alt, text=ad, fg_color=renk, corner_radius=9, height=26,
                         text_color=TEMA["metin"], font=("Segoe UI", 11)).pack(side="left", padx=(0, 7), ipadx=7)
        self._yazi(sol, variable=self.mask_aciklama, size=11, muted=True, wraplength=520, justify="left").grid(row=4, column=0, sticky="w", padx=21, pady=(5, 1))

        self._yazi(sol,variable=self.nokta_metni,size=12,wraplength=560,justify="left").grid(row=5,column=0,sticky="w",padx=21,pady=(0,10))

        sag = ctk.CTkScrollableFrame(govde, width=322, fg_color=TEMA["kart"], corner_radius=24,
                                    border_width=1, border_color=TEMA["kenar"],
                                    scrollbar_button_color=TEMA["kenar"], scrollbar_button_hover_color=TEMA["vurgu"])
        sag.grid(row=0, column=1, sticky="nsew")
        ic = ctk.CTkFrame(sag, fg_color="transparent")
        ic.pack(fill="both", expand=True, padx=10, pady=13)
        self.dugmeler = []
        self._adim(ic, 1, "Araziyi keşfet")
        satir = ctk.CTkFrame(ic, fg_color="transparent")
        satir.pack(fill="x")
        satir.grid_columnconfigure((0, 1, 2), weight=1)
        for col, text, komut, genislik in [(0, "Rastgele EuroSAT", self._rastgele_eurosat,128), (1, "Ek kısıt", self._maske_ac,70), (2,"Analiz et",self._otomatik_analiz,78)]:
            b = self._dugme(satir, text, komut, width=genislik)
            b.grid(row=0, column=col, sticky="ew", padx=(0, 5) if col < 2 else (0, 0))
            self.dugmeler.append(b)
        secenekler = ctk.CTkOptionMenu(ic, values=["Rota için arazi örneği...", "Şehir haritası", "Park alanı", "Su kıyısı"],
                                      command=self._ornek_sec, height=37, corner_radius=11,
                                      fg_color=TEMA["soluk"], button_color=TEMA["hero"], button_hover_color=TEMA["kenar"],
                                      text_color=TEMA["metin"], dropdown_fg_color="white", dropdown_text_color=TEMA["metin"],
                                      dropdown_hover_color=TEMA["soluk"], font=("Segoe UI", 12))
        secenekler.pack(fill="x", pady=(8, 19))
        self.dugmeler.append(secenekler)
        self._adim(ic, 2, "Noktaları belirle")
        modlar = ctk.CTkFrame(ic, fg_color="transparent")
        modlar.pack(fill="x")
        modlar.grid_columnconfigure((0, 1), weight=1)
        for i, (deger, text) in enumerate([("A", "A noktası"), ("B", "B noktası"), ("engel", "Engel çiz"), ("sil", "Engeli sil / aç")]):
            rb = ctk.CTkRadioButton(modlar, text=text, variable=self.mod, value=deger,
                                    fg_color=TEMA["vurgu"], hover_color=TEMA["hero"], border_color="#B47A95",
                                    text_color=TEMA["metin"], font=("Segoe UI", 12), height=30, width=128)
            rb.grid(row=i//2, column=i%2, sticky="w", pady=2)
            self.dugmeler.append(rb)
        grid = ctk.CTkFrame(ic, fg_color=TEMA["soluk"], corner_radius=14)
        grid.pack(fill="x", pady=(9, 6))
        for i, ad in enumerate(("A x", "A y", "B x", "B y")):
            grid.grid_columnconfigure(i, weight=1)
            self._yazi(grid, ad, size=11, muted=True).grid(row=0, column=i, pady=(7, 0))
            alan = ctk.CTkEntry(grid, textvariable=self.noktalar[i], width=62, height=34, corner_radius=9,
                                fg_color="white", text_color=TEMA["metin"], border_color=TEMA["kenar"],
                                border_width=1, font=("Segoe UI", 12), justify="center")
            alan.grid(row=1, column=i, padx=4, pady=(0, 9))
            alan.bind("<KeyRelease>", self._girdi_degisti)
            self.dugmeler.append(alan)
        self._yazi(ic, "Haritaya tıkla veya koordinatları yaz.\nEngelleri çizmek için sürükle.", size=11, muted=True, justify="left").pack(anchor="w", pady=(0, 15))
        self._adim(ic, 3, "Rotanı keşfet", dino="sari")
        self.hesapla = self._dugme(ic, "Rotayı keşfet", self._hesapla, primary=True)
        self.hesapla.pack(fill="x", pady=(0, 10))
        self.dugmeler.append(self.hesapla)
        sonuc_karti = ctk.CTkFrame(ic, fg_color=TEMA["soluk"], corner_radius=16)
        sonuc_karti.pack(fill="x")
        self._yazi(sonuc_karti, variable=self.tahmin, size=14, bold=True, wraplength=286, justify="left").pack(anchor="w", padx=13, pady=(10, 2))
        self._yazi(sonuc_karti, variable=self.durum, size=12, wraplength=286, justify="left").pack(anchor="w", padx=13, pady=(0, 11))
        self.kaydet = self._dugme(ic, "Sonucu kaydet", self._kaydet, state="disabled")
        self.kaydet.pack(fill="x", pady=(10, 0))
        altlik = ctk.CTkFrame(self.root, fg_color="transparent")
        altlik.grid(row=2, column=0, sticky="ew", padx=29, pady=(5, 8))
        self._yazi(altlik, "Dino Atlas  ·  Geçiş uygunluğu görüntüden tahmin edilir. Mesafe pikseldir; gerçek geçiş garantisi değildir.",
                   size=11, muted=True).pack(side="left")
        self._sticker(altlik, "mor", 112, 49).pack(side="right", padx=(12, 0))

    def _ornek_sec(self, secim):
        if self.busy or secim == "Rota için arazi örneği...":
            return
        yuksek = {"Şehir haritası":"phoenix_1280.png","Park alanı":"park_1280.png","Su kıyısı":"su_kiyisi_1280.png"}
        yol = KOK / "ornekler" / yuksek[secim]
        with Image.open(yol) as im:
            self.resim = im.convert("RGB")
        self.goruntu_yolu = yol
        noktalar = {"Şehir haritası":(430,160,1170,790),"Park alanı":(900,600,1000,600),"Su kıyısı":(1000,1000,700,100)}.get(secim,(5,8,58,55))
        self._gorseli_sifirla(noktalar)
        self._otomatik_analiz()


    def _boyut_degisti(self, event):
        if self._yeniden_cizim:
            self.root.after_cancel(self._yeniden_cizim)
        self._yeniden_cizim = self.root.after(50, self._boyutu_ciz)

    def _boyutu_ciz(self):
        self._yeniden_cizim = None
        self._ciz()

    def _noktalari_al(self):
        a = tuple(int(v.get()) for v in self.noktalar[:2])
        b = tuple(int(v.get()) for v in self.noktalar[2:])
        return a, b

    def _gecersiz_kil(self):
        self.yol = None
        self.sonuc = None
        self.kaydet.configure(state="disabled")
        self.durum.set("Noktalar güncellendi. Yeni rotanı keşfet!")

    def _girdi_degisti(self, event):
        if self.busy or event.keysym in ("Return","Tab","Shift_L","Shift_R"):
            return
        self._gecersiz_kil()
        self._ciz()

    def _ciz(self):
        cw, ch = max(2, self.canvas.winfo_width()), max(2, self.canvas.winfo_height())
        if cw < 10 or ch < 10:
            cw, ch = 520, 460
        ox, oy, vw, vh = goruntu_alani((cw, ch), self.resim.size)
        self._alan = (ox, oy, vw, vh)
        filtre = Image.Resampling.NEAREST if self.resim.size == (64, 64) else Image.Resampling.LANCZOS
        baz = self.resim.resize((vw, vh), filtre).convert("RGBA")
        rgba = np.zeros((*self.maske.shape,4),dtype=np.uint8)
        if self.eurosat_analiz is not None:
            if self.gorunum.get()=="Arazi":
                rgba[:,:,:3] = eurosat.RENKLER[self.eurosat_analiz.neden]
                rgba[:,:,3] = 115
            else:
                rgba[~self.maske] = (225,35,55,145)
                if self.gorunum.get()=="Geçiş":rgba[self.maske] = (40,190,130,45)
            rgba[self.ek_gecit & self.maske] = (35,155,225,100)
        elif self.analiz is not None and self.gorunum.get()=="Arazi":
            rgba[:,:,:3] = RENKLER[self.analiz.etiketler]
            rgba[:,:,3] = 145
        elif self.analiz is not None and self.gorunum.get()=="Geçiş":
            rgba[~self.maske] = (225,60,90,145)
            rgba[self.maske] = (40,190,130,60)
        rgba[self.ek_engel] = (150,20,45,190)
        katman = Image.fromarray(rgba).resize((vw,vh),Image.Resampling.NEAREST)
        baz = Image.alpha_composite(baz,katman)
        c = ImageDraw.Draw(baz)
        sx, sy = vw / self.resim.width, vh / self.resim.height
        def ekranda(n):
            return ((n[0] + 0.5) * sx, (n[1] + 0.5) * sy)
        if self.yol and len(self.yol) > 1:
            c.line([ekranda(n) for n in self.yol], fill="#FFEB00", width=4)
        try:
            a, b = self._noktalari_al()
            for ad, n, renk in [("A", a, "#00FF99"), ("B", b, "#00CCFF")]:
                x, y = ekranda(n)
                c.ellipse((x-8, y-8, x+8, y+8), fill=renk, outline="black", width=2)
                c.rectangle((x+10, y-9, x+24, y+9), fill="white")
                c.text((x+12, y-7), ad, fill="black")
        except ValueError:
            pass
        self.affiche = baz.convert("RGB")
        self.photo = ImageTk.PhotoImage(self.affiche)
        self.canvas.delete("all")
        self.canvas.create_image(ox, oy, anchor="nw", image=self.photo)

    def _tikla(self, event, surukleniyor=False):
        if self.busy:
            return
        if not surukleniyor:
            self._son_firca = None
        nokta = piksel_noktasi(event.x,event.y,self._alan,self.resim.size)
        if nokta is None:
            self._son_firca = None
            return
        x,y = nokta
        mod = self.mod.get()
        if mod in ("A","B"):
            i = 0 if mod=="A" else 2
            self.noktalar[i].set(str(x));self.noktalar[i+1].set(str(y))
        elif self.analiz is not None or self.resim.size==(64,64):
            r = max(1,round(self.resim.width/200))
            engel_boya(self.ek_engel,nokta,self._son_firca,yaricap=r,sil=mod=="sil")
            if self.resim.size==(64,64):
                engel_boya(self.ek_gecit,nokta,self._son_firca,yaricap=r,sil=mod!="sil")
            self._son_firca = nokta
            self._gecisi_guncelle()
        self._gecersiz_kil()
        if self.analiz is not None:
            aciklama = nokta_bilgisi(self.analiz,nokta,self.maske)
            if self.ek_engel[y,x]:
                aciklama += " · Ayrıca elle eklenen engel var"
            self.nokta_metni.set(f"({x}, {y}) · {aciklama}")
            if not self.maske[y,x]:
                self.durum.set("Bu noktada geçiş kapalı. "+aciklama)
        elif self.eurosat_analiz is not None:
            aciklama = eurosat.nokta_bilgisi(self.eurosat_analiz,nokta,self.maske,self.ek_gecit,self.ek_engel)
            self.nokta_metni.set(f"({x}, {y}) · {aciklama}")
        self._ciz()


    def _surukle(self, event):
        if self.mod.get() in ("engel", "sil"):
            self._tikla(event,surukleniyor=True)

    def _rastgele_eurosat(self):
        if self.busy:
            return
        try:
            havuz = sorted((KOK / "ornekler/eurosat_rastgele").glob("*.jpg"))
            adaylar = [p for p in havuz if p != self.goruntu_yolu]
            if not adaylar:
                raise ValueError("Rastgele EuroSAT örnek havuzu bulunamadı.")
            yol = random.choice(adaylar)
            with Image.open(yol) as im:
                yeni = im.convert("RGB")
            if yeni.size != (64,64):
                raise ValueError("EuroSAT örneği 64×64 olmalıdır.")
            self.resim = yeni
            self.goruntu_yolu = yol
            self.gorunum.set("Görüntü")
            self._gorseli_sifirla((5,8,58,55))
            self._otomatik_analiz()
        except (OSError,ValueError) as exc:
            self.durum.set(f"EuroSAT örneği açılamadı: {exc}")


    def _maske_ac(self):
        if self.analiz is None and self.eurosat_analiz is None:
            self.durum.set("Önce görüntünün analizini tamamla.")
            return
        yol = filedialog.askopenfilename(title="Ek kısıt: siyah kapalı, beyaz otomatik kararı korur",filetypes=[("PNG maske","*.png")])
        if not yol:
            return
        try:
            self.dis_maske = maske_yukle(yol,self.resim.size)
            self._gecisi_guncelle();self._gecersiz_kil();self._ciz()
            self.durum.set("Dış kısıt yüklendi. Otomatik kapalı alanlar açılamaz; sadece ek alanlar kapatılır.")
        except (OSError,ValueError) as exc:
            self.durum.set(f"Kısıt açılamadı: {exc}")


    def _hesapla(self):
        if self.busy:
            return
        if self.analiz is None and self.eurosat_analiz is None:
            self.durum.set("Önce görüntünün otomatik analizini tamamla.")
            return
        try:
            a,b = self._noktalari_al()
        except ValueError:
            self.durum.set("A ve B koordinatlarını tamsayı olarak yaz.")
            return
        self._mesgul(True)
        self.durum.set("Dino ekibi rotanı hazırlıyor…")
        analiz = self.analiz
        eurosat_analiz = self.eurosat_analiz
        ek,dis = self.ek_engel.copy(),None if self.dis_maske is None else self.dis_maske.copy()
        gecit = self.ek_gecit.copy()
        def isci():
            try:
                if eurosat_analiz is not None:
                    sonuc,maske = eurosat.rota_hesapla(eurosat_analiz,a,b,ek,gecit,dis)
                else:
                    sonuc,maske,maliyet = rota_hesapla(analiz,a,b,ek_engel=ek,dis_maske=dis)
                self.mesajlar.put(("rota",sonuc))
            except Exception as exc:
                self.mesajlar.put(("hata",str(exc)))
        threading.Thread(target=isci,daemon=True).start()


    def _kuyruk(self):
        try:
            while True:
                tur,veri = self.mesajlar.get_nowait()
                if tur=="ilerleme":
                    self.durum.set(veri)
                    continue
                self._mesgul(False)
                if tur=="analiz":
                    self.analiz = veri
                    self.ek_engel = np.zeros_like(veri.etiketler,dtype=bool)
                    self.dis_maske = None
                    self._gecisi_guncelle()
                    ust = sorted(veri.ozet(),key=lambda x:x['yuzde'],reverse=True)[:3]
                    self.tahmin.set("Arazi tahmini\n"+" · ".join(f"{x['sinif']} %{x['yuzde']:.0f}" for x in ust))
                    self.durum.set("Otomatik analiz hazır. Engel çizmeden A ve B'yi seçip Rotayı keşfet'e basabilirsin.")
                    self.nokta_metni.set("Arazi: bina pembe · su mavi · çimen açık yeşil · ağaç koyu yeşil · yol gri. Geçiş: yeşil açık / kırmızı kapalı. Bir noktayı seçerek nedenini incele.")
                    self._ciz()
                elif tur=="eurosat":
                    tahminler,self.eurosat_analiz = veri
                    self.cnn_tahminleri = tahminler
                    self.ek_engel = np.zeros((64,64),dtype=bool)
                    self.ek_gecit = np.zeros_like(self.ek_engel)
                    self.dis_maske = None
                    t=tahminler[0]
                    self.tahmin.set(f"EuroSAT CNN: {t['turkce']}\nSoftmax skoru %{100*t['softmax_skoru']:.1f}")
                    self._gecisi_guncelle()
                    onerilen = eurosat.nokta_oner(self.maske) if self._nokta_oner else None
                    if onerilen:
                        for v,n in zip(self.noktalar,(*onerilen[0],*onerilen[1])):v.set(str(n))
                    self._nokta_oner = False
                    self.durum.set("Otomatik EuroSAT engel tahmini hazır. Kırmızı bölgeler kapalı. Rotayı keşfet'e bas; hatalı tahminleri Engeli sil / aç ile düzeltebilirsin.")
                    if not self.maske.any():self.durum.set("Bu görüntüde açık bölge bulunamadı. Rota çizilmez; başka örnek seç veya tahmini elle düzelt.")
                    self.nokta_metni.set(f"{self.goruntu_yolu.name} · Kırmızı: tahmini engel · Mavi: elle açılan geçit. Yapı/açık zemin tahmini hatalı olabilir; bir noktaya tıklayarak gerekçeyi incele.")
                    self._ciz()
                elif tur=="rota":
                    self.sonuc = {**veri,"goruntu":self.goruntu_yolu.name}
                    if self.cnn_tahminleri is not None:
                        self.sonuc['cnn_tahminleri'] = self.cnn_tahminleri
                    self.yol = veri['rota']
                    self.kaydet.configure(state="normal")
                    if veri['durum']=="rota_hazir":
                        self.durum.set(f"Rota hazır: {veri['uzunluk_piksel']:.1f} piksel\nArazi maliyeti: {veri['arazi_maliyeti']:.1f}\nElle eklenen engel: {veri['elle_engel_pikseli']} piksel"+(f"\nOtomatik engel: {veri['otomatik_engel_pikseli']} piksel" if 'otomatik_engel_pikseli' in veri else ''))
                    else:
                        self.durum.set("Rota oluşturulmadı. "+veri['aciklama'])
                    self.nokta_metni.set(veri['aciklama'])
                    self._ciz()
                else:
                    self._gecersiz_kil()
                    self.durum.set(f"İşlem tamamlanamadı: {veri}")
        except queue.Empty:
            pass
        self.root.after(100,self._kuyruk)


    def _kaydet(self):
        if self.sonuc is None or self.busy:
            return
        try:
            if tuple(map(tuple, self._noktalari_al())) != (tuple(self.sonuc['baslangic']), tuple(self.sonuc['bitis'])):
                self._gecersiz_kil()
                self.durum.set("Koordinatlar değişti. Kaydetmeden önce yeniden hesaplayın.")
                return
            hedef = KOK / "sonuclar/arayuz" / ("eurosat" if self.resim.size==(64,64) else "arazi")
            hedef.mkdir(parents=True, exist_ok=True)
            buyuk = self.resim.copy()
            if self.eurosat_analiz is not None:
                rgba=np.zeros((64,64,4),dtype=np.uint8);rgba[~self.maske]=(225,35,55,145)
                buyuk=Image.alpha_composite(buyuk.convert('RGBA'),Image.fromarray(rgba)).convert('RGB')
            cizim = ImageDraw.Draw(buyuk)
            kalinlik = max(2, round(self.resim.width / 160))
            if len(self.yol) > 1:
                cizim.line(self.yol, fill="#FFEB00", width=kalinlik)
            for ad, nokta, renk in [("A", self.sonuc['baslangic'], '#00FF99'),
                                    ("B", self.sonuc['bitis'], '#00CCFF')]:
                x, y = nokta
                r = max(3, kalinlik)
                cizim.ellipse((x-r, y-r, x+r, y+r), fill=renk, outline='black')
                cizim.text((x+r+2, y), ad, fill='white', stroke_width=1, stroke_fill='black')
            buyuk.save(hedef / "rota.png")
            Image.fromarray(self.maske.astype(np.uint8) * 255).save(hedef / "maske.png")
            if self.eurosat_analiz is not None:
                eurosat.analiz_kaydet(self.eurosat_analiz,hedef)
            elif self.analiz is not None:
                analiz_kaydet(self.analiz,hedef)
            else:
                (hedef / "arazi_analizi.json").write_text(json.dumps({"analiz_turu":"elle_maske","otomatik_engel_tespiti":False,"not":"EuroSAT CNN bu geçiş maskesini üretmez. Çizilmeyen alanlar açık kabul edilir."},ensure_ascii=False,indent=2),encoding="utf-8")
            Image.fromarray(self.ek_engel.astype(np.uint8)*255).save(hedef / "elle_eklenen_engeller.png")
            Image.fromarray(self.ek_gecit.astype(np.uint8)*255).save(hedef / "elle_acilan_gecitler.png")
            self.resim.save(hedef / "goruntu.png")
            (hedef / "sonuc.json").write_text(json.dumps(self.sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
            self.durum.set(f"Kaydedildi: {hedef.relative_to(KOK)}\nrota.png, maske.png, goruntu.png, sonuc.json")
        except (OSError, ValueError) as exc:
            self.durum.set(f"Kaydetme başarısız: {exc}")

    def _gorseli_sifirla(self, noktalar):
        self.analiz = None
        self.eurosat_analiz = None
        self._nokta_oner = True
        self.cnn_tahminleri = None
        self._son_firca = None
        self.maske = np.zeros((self.resim.height,self.resim.width),dtype=bool)
        self.ek_engel = np.zeros_like(self.maske)
        self.ek_gecit = np.zeros_like(self.maske)
        self.dis_maske = None
        if self.resim.size==(64,64):
            self._gecisi_guncelle()
        for degisken,deger in zip(self.noktalar,noktalar):
            degisken.set(str(deger))
        self.boyut_etiketi.set(f"{self.resim.width} × {self.resim.height}")
        if self.resim.size!=(64,64):
            self.mask_aciklama.set("Otomatik arazi analizi bekleniyor")
        self.tahmin.set("Araziyi inceliyoruz…")
        self.nokta_metni.set("Analiz hazır olduğunda bir noktayı seçerek geçiş kararını görebilirsin.")
        self._gecersiz_kil()
        self._ciz()

    def _mesgul(self, deger):
        self.busy = deger
        for dugme in self.dugmeler:
            dugme.configure(state="disabled" if deger else "normal")
        self.kaydet.configure(state="disabled" if deger or self.sonuc is None else "normal")

    def _otomatik_analiz(self):
        if self.busy:
            return
        self._gecersiz_kil()
        self._mesgul(True)
        self.durum.set("Dino ekibi görüntüden arazi sınıflarını çıkarıyor…")
        resim = self.resim.copy()
        def isci():
            try:
                if resim.size == (64,64):
                    if self.model is None:
                        self.model,self.kayit,self.cihaz = modeli_yukle(KOK/"sonuclar/cnn/en_iyi_model.pt")
                    tahminler = tahmin_et(resim,self.model,self.kayit,self.cihaz)
                    self.mesajlar.put(("ilerleme","EuroSAT: bölgesel CNN kanıtı ve renk/doku analizi hazırlanıyor…"))
                    sonuc = eurosat.analiz_et(resim,self.model,self.kayit,self.cihaz)
                    self.mesajlar.put(("eurosat",(tahminler,sonuc)))
                else:
                    analiz = analiz_et(resim,ilerleme=lambda i,n:self.mesajlar.put(("ilerleme",f"Arazi analizi: {i}/{n} parça")))
                    self.mesajlar.put(("analiz",analiz))
            except Exception as exc:
                self.mesajlar.put(("hata",str(exc)))
        threading.Thread(target=isci,daemon=True).start()

    def _gecisi_guncelle(self):
        if self.eurosat_analiz is not None:
            self.maske = eurosat.gecis_haritasi(self.eurosat_analiz,self.ek_engel,self.ek_gecit,self.dis_maske)
            self.maliyet = self.eurosat_analiz.maliyet
            self.mask_aciklama.set(f"EuroSAT tahmini · Kapalı alan %{100*self.eurosat_analiz.engel.mean():.0f} · Açık alan %{100*self.maske.mean():.0f} · Elle düzeltme: {int(self.ek_engel.sum()+self.ek_gecit.sum())} piksel")
            return
        if self.analiz is None:
            if self.resim.size==(64,64):
                self.maske = np.zeros_like(self.ek_engel)
                self.maliyet = np.ones(self.maske.shape,dtype=np.float32)
                if self.dis_maske is not None:
                    self.maske &= self.dis_maske
                self.mask_aciklama.set("EuroSAT otomatik engel analizi bekleniyor; rota henüz etkin değil")
            return
        self.maske,self.maliyet = gecis_haritasi(self.analiz)
        self.maske &= ~self.ek_engel
        if self.dis_maske is not None:
            self.maske &= self.dis_maske
        ek = int(self.ek_engel.sum())
        self.mask_aciklama.set(f"Otomatik arazi tahmini · Geçilebilir %{100*self.maske.mean():.1f} · Elle eklenen engel: {ek} piksel")

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description="Dino Atlas arazi ve rota gösterimi")
    parser.add_argument('--eurosat',action='store_true',help='Rastgele EuroSAT ile aç')
    parser.add_argument('--eurosat-ornek',help='Paket içindeki belirli EuroSAT dosyasıyla aç; örnek: Industrial_173.jpg')
    args=parser.parse_args()
    pencere = ctk.CTk()
    Uygulama(pencere,eurosat_baslat=args.eurosat or bool(args.eurosat_ornek),eurosat_ornek=args.eurosat_ornek)
    pencere.after(250, pencere.deiconify)
    pencere.mainloop()
