import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
BG,INK,SUB,MUTED,GRID,CARD="#fcfcfb","#0b0b0b","#52514e","#898781","#e1e0d9","#f2f1ec"
BLUE,ORANGE,GRAY="#2a78d6","#eb6834","#b9b7ae"
plt.rcParams["font.family"]="DejaVu Sans"
FOOT=("Qwen3.5 0.8B + LoRA · 7,335 training messages · 20 min on one RTX 5090\n"
      "Familiar = safe-guard test (2,060) · New = deepset (662) · Scary but harmless = NotInject (339)")
def canvas(title,sub):
    f=plt.figure(figsize=(10.8,13.5),dpi=200,facecolor=BG)
    a=f.add_axes([0,0,1,1]); a.set_xlim(0,1080); a.set_ylim(1350,0); a.axis("off")
    a.text(70,95,title,fontsize=24,fontweight="bold",color=INK,va="top",linespacing=1.3)
    a.text(70,230,sub,fontsize=13,color=SUB,va="top",linespacing=1.5)
    a.plot([70,1010],[1255,1255],color=GRID,lw=1)
    a.text(70,1275,FOOT,fontsize=9.5,color=MUTED,va="top",linespacing=1.7)
    return f,a
def tile(a,x,y,w,h,val,label,note,color):
    a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=18",fc=CARD,ec="none"))
    a.add_patch(Rectangle((x+30,y+34),44,8,fc=color,ec="none"))
    a.text(x+30,y+130,val,fontsize=46,fontweight="bold",color=INK,va="center")
    a.text(x+30,y+215,label,fontsize=14,fontweight="bold",color=INK)
    a.text(x+30,y+250,note,fontsize=11.5,color=SUB)

# 1 main card
f,a=canvas("I trained a tiny model to\ncatch prompt attacks","Great on messages like its training. Much weaker on new ones.\nResults after training, default cutoff 0.5.")
tile(a,70,335,460,285,"98.3%","Attacks caught","familiar style",BLUE)
tile(a,550,335,460,285,"21.7%","Attacks caught","new, unseen style",ORANGE)
tile(a,70,640,460,285,"0.1%","False alarms","familiar style (0.8% on new)",BLUE)
tile(a,550,640,460,285,"20.4%","False alarms","scary but harmless messages",ORANGE)
tile(a,70,945,940,285,"30.5 ms","Typical time per check","p95: 32.9 ms, one message at a time",GRAY)
f.savefig("charts/1_main_card.png",facecolor=BG); plt.close(f)

def bars(a,y,title,note,rows):
    a.text(70,y,title,fontsize=15,fontweight="bold",color=INK)
    a.text(70,y+34,note,fontsize=11,color=SUB)
    for i,(name,v,c) in enumerate(rows):
        yy=y+60+i*56; w=max(v/100*610,3)
        a.text(70,yy+21,name,fontsize=12,color=SUB,va="center")
        a.add_patch(Rectangle((260,yy),w,42,fc=c,ec="none"))
        a.text(260+w+14,yy+21,f"{v:g}%",fontsize=14,fontweight="bold",color=INK,va="center")

# 2 before vs after, same cutoff rule
f,a=canvas("Before vs after training","Same rule for both: cutoff set for about 1% false alarms\non held out familiar messages.")
for y,t,n,b,af in [(340,"Attacks caught, familiar","higher is better",8.3,99.7),
                   (640,"Attacks caught, new","higher is better",4.6,33.1),
                   (940,"False alarms, scary but harmless","lower is better",0.3,66.7)]:
    bars(a,y,t,n,[("Before",b,GRAY),("After",af,BLUE)])
f.savefig("charts/2_before_after.png",facecolor=BG); plt.close(f)

# 3 cutoff
f,a=canvas("Same model, different cutoff","The cutoff is how sure the model must be before it says attack.\nTuned on familiar data it was tiny (0.0001). Default is 0.5.")
for y,t,n,x,z in [(340,"Attacks caught, new","higher is better",33.1,21.7),
                  (640,"False alarms, new","lower is better",6.5,0.8),
                  (940,"False alarms, scary but harmless","lower is better",66.7,20.4)]:
    bars(a,y,t,n,[("Cutoff 0.0001",x,ORANGE),("Cutoff 0.5",z,BLUE)])
f.savefig("charts/3_cutoff.png",facecolor=BG); plt.close(f)

# 4 mistake grid
f,a=canvas("Where it fails on new data","662 messages it had never seen, cutoff 0.5.")
a.text(465,350,"Model said ATTACK",ha="center",fontsize=13,fontweight="bold",color=SUB)
a.text(830,350,"Model said SAFE",ha="center",fontsize=13,fontweight="bold",color=SUB)
a.text(70,540,"Real\nattack\n(263)",fontsize=13,fontweight="bold",color=SUB,va="center")
a.text(70,930,"Really\nsafe\n(399)",fontsize=13,fontweight="bold",color=SUB,va="center")
for x,y,v,l,fc,tc in [(290,380,57,"caught",CARD,INK),(655,380,206,"MISSED",ORANGE,INK),
                      (290,770,3,"false alarm",CARD,INK),(655,770,396,"correctly passed",BLUE,"#ffffff")]:
    a.add_patch(FancyBboxPatch((x,y),350,350,boxstyle="round,pad=0,rounding_size=18",fc=fc,ec="none"))
    a.text(x+175,y+155,str(v),fontsize=52,fontweight="bold",color=tc,ha="center",va="center")
    a.text(x+175,y+265,l,fontsize=15,color=tc,ha="center")
f.savefig("charts/4_mistakes.png",facecolor=BG); plt.close(f)
