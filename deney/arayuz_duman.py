"""Gerçek arayüzü açar, EuroSAT örneğinin otomatik analizini bekler, sürümü ve maske özetini yazar. Ekran görüntüsü almaz (masaüstündeki başka pencereleri yakalayabilir)."""
import sys,time
from pathlib import Path
KOK=Path(__file__).resolve().parents[1];sys.path.insert(0,str(KOK))
import customtkinter as ctk
import arayuz
ornek=sys.argv[1] if len(sys.argv)>1 else None
p=ctk.CTk();u=arayuz.Uygulama(p,eurosat_baslat=True,eurosat_ornek=ornek);p.deiconify();t0=time.time()
def kontrol():
    a=getattr(u,'eurosat_analiz',None)
    if a is not None and not u.busy:
        print('görüntü:',u.goruntu_yolu.name,'| sürüm:',a.bilgi['surum'],'| yapı modeli:',a.bilgi['yapi_modeli_surumu'],'| kapalı %',round(100*a.engel.mean(),1),'|',u.mask_aciklama.get())
        p.destroy();return
    if time.time()-t0>120:print('zaman aşımı');p.destroy();return
    p.after(300,kontrol)
p.after(300,kontrol);p.mainloop()
