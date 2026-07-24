"""Render the compact three-way score card."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT=Path(__file__).parent; W,H=1000,592; BG=(15,17,23); TEXT=(232,234,240); MUTED=(139,146,166); DIM=(95,102,120); RULE=(42,47,60); C=[(76,201,240),(199,125,255),(61,220,151)]
def f(n,b=False): return ImageFont.truetype('/usr/share/fonts/truetype/lato/Lato-Black.ttf' if b else '/usr/share/fonts/truetype/lato/Lato-Regular.ttf',n)
def card(t):
    im=Image.new('RGB',(W,H),BG); d=ImageDraw.Draw(im)
    d.text((55,48),'KIMI K3  vs  GLM 5.2  vs  FABLE 5',font=f(18,True),fill=DIM)
    d.text((55,105),t,font=f(30,True),fill=TEXT)
    d.line((55,155,945,155),fill=RULE)
    for i,n in enumerate(['KIMI K3','GLM 5.2','FABLE 5']):
        x=55+i*305; d.text((x+250,180),n,font=f(21,True),fill=C[i],anchor='ra')
    rows=[('Source LOC',['2,562','5,761','3,037']),('Tests passing',['45 / 45','83 / 83','37 / 37']),('Artifact score',['68','54','61'])]
    for j,(label,vals) in enumerate(rows):
        y=230+j*85; d.text((55,y),label,font=f(20),fill=MUTED)
        for i,v in enumerate(vals): d.text((55+i*305+250,y-4),v,font=f(31,True),fill=C[i],anchor='ra')
    d.line((55,500,945,500),fill=RULE)
    d.text((55,530),'All native suites pass · proxy/leakage probes still matter · n = 1 artifact per model',font=f(14),fill=DIM)
    return im
def main():
    OUT.joinpath('stills').mkdir(exist_ok=True); ims=[card('THE NUMBERS'),card('EXECUTION OVER IMPRESSION'),card('A GREEN SUITE IS NOT ENOUGH')]; frames=[]
    for i,im in enumerate(ims): im.save(OUT/'stills'/f'short-{i+1}.png'); frames += [im.copy() for _ in range(25)]; [fr.putpixel((0, 0), (15 + (j & 1), 17, 23)) for j, fr in enumerate(frames[-25:])]
    frames[0].save(OUT/'comparison-short.gif',save_all=True,append_images=frames[1:],duration=80,loop=0,disposal=1,optimize=False)
    print(f"{OUT/'comparison-short.gif'}  {len(frames)} frames")
if __name__=='__main__': main()
