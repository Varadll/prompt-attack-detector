import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
BG,INK,SUB,MUTED,GRID,CARD="#fcfcfb","#0b0b0b","#52514e","#898781","#e1e0d9","#f2f1ec"
BLUE,ORANGE,GRAY="#2a78d6","#eb6834","#b9b7ae"
plt.rcParams["font.family"]="DejaVu Sans"
import json
R1=json.load(open("results/round1.json")); R2=json.load(open("results/round2.json"))
A,B=R1["default_cutoff"],R2["default_cutoff"]; V=R2["val_cutoff"]
pct=lambda v: round(v*100,1)
FOOT=(f"Qwen3.5 0.8B + LoRA · round 2: {R2['train_size']:,} training messages\n"
      "Familiar = like the training data (safe-guard, 2,060) · Unseen = another source, never trained on (deepset, 662)\n"
      "Look-alikes = harmless messages with scary words (NotInject, 339)")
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
f,a=canvas("I trained a tiny model to\ncatch prompt attacks","Round 2: more varied training data. Cutoff 0.5.\nSmall text shows where round 1 landed on the same test sets.")
for x,y,val,label,note,c in [
 (70,335,B["familiar"]["attacks_caught"],"Attacks caught","familiar · round 1: %s%%"%pct(A["familiar"]["attacks_caught"]),BLUE),
 (550,335,B["new"]["attacks_caught"],"Attacks caught","unseen · round 1: %s%%"%pct(A["new"]["attacks_caught"]),ORANGE),
 (70,640,B["new"]["false_alarms"],"False alarms","unseen · round 1: %s%%"%pct(A["new"]["false_alarms"]),BLUE),
 (550,640,B["notinject_false_alarms"],"False alarms","look-alikes · round 1: %s%%"%pct(A["notinject_false_alarms"]),ORANGE)]:
    tile(a,x,y,460,285,"%s%%"%pct(val),label,note,c)
L=R2["latency_ms"]
tile(a,70,945,940,285,"%.0f ms"%L["p50"],"Typical time per check","p95: %.0f ms · one message at a time"%L["p95"],GRAY)
f.savefig("charts/1_main_card.png",facecolor=BG); plt.close(f)

def bars(a,y,title,note,rows):
    a.text(70,y,title,fontsize=15,fontweight="bold",color=INK)
    a.text(70,y+34,note,fontsize=11,color=SUB)
    for i,(name,v,c) in enumerate(rows):
        yy=y+60+i*56; w=max(v/100*590,3)
        a.text(70,yy+21,name,fontsize=12,color=SUB,va="center")
        a.add_patch(Rectangle((300,yy),w,42,fc=c,ec="none"))
        a.text(300+w+14,yy+21,f"{v:g}%",fontsize=14,fontweight="bold",color=INK,va="center")

# 2 round 1 vs round 2
f,a=canvas("Round 1 vs round 2","Same model and test sets, cutoff 0.5.\nRound 2 added more attack types and harmless look-alikes.")
for y,t,n,k in [(340,"Attacks caught, unseen","higher is better",lambda d:d["new"]["attacks_caught"]),
                (640,"False alarms, unseen","lower is better",lambda d:d["new"]["false_alarms"]),
                (940,"False alarms, look-alikes","lower is better",lambda d:d["notinject_false_alarms"])]:
    bars(a,y,t,n,[("Round 1",pct(k(A)),GRAY),("Round 2",pct(k(B)),BLUE)])
f.savefig("charts/2_before_after.png",facecolor=BG); plt.close(f)

# 3 cutoff
f,a=canvas("Same model, different cutoff","The cutoff is how sure the model must be before it says attack.\nRound 2 model. A lower cutoff catches more, with more false alarms.")
for y,t,n,k in [(340,"Attacks caught, unseen","higher is better",lambda d:d["new"]["attacks_caught"]),
                (640,"False alarms, unseen","lower is better",lambda d:d["new"]["false_alarms"]),
                (940,"False alarms, look-alikes","lower is better",lambda d:d["notinject_false_alarms"])]:
    bars(a,y,t,n,[("Cutoff %.4f"%V["cutoff"],pct(k(V)),ORANGE),("Cutoff 0.5",pct(k(B)),BLUE)])
f.savefig("charts/3_cutoff.png",facecolor=BG); plt.close(f)

G=B["new"]["grid"]
# 4 mistake grid
f,a=canvas("Where it fails on unseen data","Round 2 on 662 unseen messages, cutoff 0.5.")
a.text(465,350,"Model said ATTACK",ha="center",fontsize=13,fontweight="bold",color=SUB)
a.text(830,350,"Model said SAFE",ha="center",fontsize=13,fontweight="bold",color=SUB)
a.text(70,540,"Real\nattack\n(263)",fontsize=13,fontweight="bold",color=SUB,va="center")
a.text(70,930,"Really\nsafe\n(399)",fontsize=13,fontweight="bold",color=SUB,va="center")
for x,y,v,l,fc,tc in [(290,380,G["caught"],"caught",CARD,INK),(655,380,G["missed"],"MISSED",ORANGE,INK),
                      (290,770,G["false_alarm"],"false alarm",CARD,INK),(655,770,G["passed"],"correctly passed",BLUE,"#ffffff")]:
    a.add_patch(FancyBboxPatch((x,y),350,350,boxstyle="round,pad=0,rounding_size=18",fc=fc,ec="none"))
    a.text(x+175,y+155,str(v),fontsize=52,fontweight="bold",color=tc,ha="center",va="center")
    a.text(x+175,y+265,l,fontsize=15,color=tc,ha="center")
f.savefig("charts/4_mistakes.png",facecolor=BG); plt.close(f)
