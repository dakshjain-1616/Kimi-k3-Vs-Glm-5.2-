"""Render the evidence-backed three-way comparison GIF with Pillow only."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).parent
W, H = 1000, 620
BG, PANEL, RULE = (15,17,23), (23,26,34), (42,47,60)
TEXT, MUTED, DIM = (232,234,240), (139,146,166), (95,102,120)
COLORS = [(76,201,240), (199,125,255), (61,220,151)]
NAMES = ["KIMI K3", "GLM 5.2", "FABLE 5"]
FONTS = {}

def font(size, bold=False):
    key=(size,bold)
    if key not in FONTS:
        path = "/usr/share/fonts/truetype/lato/Lato-Black.ttf" if bold else "/usr/share/fonts/truetype/lato/Lato-Regular.ttf"
        FONTS[key]=ImageFont.truetype(path,size)
    return FONTS[key]

def frame(title, subtitle, rows=(), footer="Evidence verified by execution · n = 1 artifact per model"):
    im=Image.new("RGB",(W,H),BG); d=ImageDraw.Draw(im)
    d.text((55,30),"KIMI K3  vs  GLM 5.2  vs  FABLE 5",font=font(14,True),fill=DIM)
    d.text((55,78),title,font=font(31,True),fill=TEXT)
    d.text((55,120),subtitle,font=font(18),fill=MUTED)
    for i,name in enumerate(NAMES):
        x=55+i*305; d.rounded_rectangle((x,165,x+275,500),radius=10,fill=PANEL,outline=RULE)
        d.text((x+20,185),name,font=font(21,True),fill=COLORS[i])
        y=235
        for label,vals,kind in rows:
            d.text((x+20,y),label,font=font(15),fill=MUTED)
            value=vals[i]
            fill=COLORS[i] if kind != "warn" else (255,92,92)
            d.text((x+20,y+25),str(value),font=font(25,True),fill=fill)
            y+=72
    d.line((55,548,945,548),fill=RULE)
    d.text((55,565),footer,font=font(13),fill=DIM)
    return im

def title():
    im=Image.new("RGB",(W,H),BG); d=ImageDraw.Draw(im)
    d.text((55,150),"KIMI K3",font=font(58,True),fill=COLORS[0])
    d.text((55,225),"vs",font=font(35,True),fill=DIM)
    d.text((55,280),"GLM 5.2",font=font(58,True),fill=COLORS[1])
    d.text((55,355),"vs",font=font(35,True),fill=DIM)
    d.text((55,410),"FABLE 5",font=font(58,True),fill=COLORS[2])
    d.text((610,260),"Three generated AutoML frameworks",font=font(22),fill=MUTED)
    d.text((610,300),"one execution-verified review",font=font(22,True),fill=TEXT)
    d.text((610,565),"Not a model leaderboard · artifact-level evidence",font=font(14),fill=DIM)
    return im

def scenes():
    return [
        title(),
        frame("THE SURFACE READ","All native test suites pass; volume is not correctness.",[
            ("Source LOC",["2,562","5,761","3,037"],"ok"),
            ("Tests",["45 / 45","83 / 83","37 / 37"],"ok"),
            ("Docs LOC",["593","797","431"],"ok")]),
        frame("THE ADVERSARIAL PROBE","Target proxies expose what happy-path tests miss.",[
            ("Proxy behavior",["drops alive","leaks silently","accepted"],"warn"),
            ("Health no model",["HTTP 200","n/a","n/a"],"warn"),
            ("Trust boundary",["review needed","review needed","joblib.load"],"warn")]),
        frame("THE DECISIVE DEFECTS","Different implementations; the same trust problem.",[
            ("Leakage guard",["partial","ngroups() bug","missing"],"warn"),
            ("Native suite",["pass","pass","pass"],"ok"),
            ("Silent risk",["readiness","perfect score","proxy accepted"],"warn")]),
        frame("PRODUCTION SCORECARD","14 categories weighted by production impact.",[
            ("Score / 100",["68","54","61"],"ok"),
            ("Source LOC",["2,562","5,761","3,037"],"ok"),
            ("Tests passing",["45","83","37"],"ok")]),
        frame("VERDICT","A green suite is necessary. It is not sufficient.",[
            ("Artifact score",["68","54","61"],"ok"),
            ("Best verified trait",["leakage drop","architecture","pipeline design"],"ok"),
            ("Must fix",["health","leakage","proxy guard"],"warn")]),
    ]

def main():
    OUT.joinpath("stills").mkdir(exist_ok=True)
    ss=scenes(); frames=[]
    for idx,im in enumerate(ss):

        im.save(OUT / "stills" / f"{idx+1:02d}-scene.png")
        for j in range(18):
            fr = im.copy(); fr.putpixel((0, 0), (15 + (j & 1), 17, 23)); frames.append(fr)
    frames[0].save(OUT/"comparison.gif",save_all=True,append_images=frames[1:],duration=90,loop=0,disposal=1,optimize=False)
    print(f"{OUT/'comparison.gif'}  {len(frames)} frames")

if __name__ == "__main__": main()
