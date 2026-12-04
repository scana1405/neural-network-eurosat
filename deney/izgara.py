"""64×64 görüntüyü etiketleme için 10× büyütür; 8 pikselde bir koordinat ızgarası çizer. Model çalıştırmaz."""
import sys
from pathlib import Path
from PIL import Image,ImageDraw
S=10
def izgara(src,dst,mask=None):
    im=Image.open(src).convert('RGB').resize((64*S,64*S),Image.NEAREST)
    pad=Image.new('RGB',(64*S+40,64*S+40),'white');pad.paste(im,(40,40));d=ImageDraw.Draw(pad)
    for i in range(0,65,4):
        c=(255,255,0) if i%8==0 else (90,90,90);w=1
        if i%8==0 or True:
            d.line([(40+i*S,40),(40+i*S,40+64*S)],fill=c,width=w);d.line([(40,40+i*S),(40+64*S,40+i*S)],fill=c,width=w)
        if i%8==0 and i<64:d.text((40+i*S+2,25),str(i),fill='black');d.text((5,40+i*S+2),str(i),fill='black')
    if mask is not None:
        m=Image.open(mask).resize((64*S,64*S),Image.NEAREST);ov=Image.new('RGBA',pad.size,(0,0,0,0));od=ImageDraw.Draw(ov)
        import numpy as np;a=np.asarray(m)
        for y in range(64):
            for x in range(64):
                v=a[y*S,x*S]
                if v==255:od.rectangle([40+x*S,40+y*S,40+x*S+S-1,40+y*S+S-1],outline=(255,0,0,255),width=2)
                elif v==0:od.rectangle([40+x*S+3,40+y*S+3,40+x*S+S-4,40+y*S+S-4],fill=(0,255,255,200))
        pad=Image.alpha_composite(pad.convert('RGBA'),ov).convert('RGB')
    pad.save(dst)
if __name__=='__main__':izgara(sys.argv[1],sys.argv[2],sys.argv[3] if len(sys.argv)>3 else None)
