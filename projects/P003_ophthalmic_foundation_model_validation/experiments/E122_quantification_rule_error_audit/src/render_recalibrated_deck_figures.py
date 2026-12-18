"""E122 deck figures of the earlier DR slides (run v02_recalibrated: reason asymmetry, missed eyes, measurement cleaning
before/after). Superseded in the deck on 2026-11-18 by render_measurement_enhanced_deck_figures.py; kept for provenance.

Usage: render_recalibrated_deck_figures.py <out_dir>
"""
import os, sys
OUT = sys.argv[1]
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
NAVY,ORANGE,TEAL,GREY="1F3A68","C2410C","0F766E","64748B"; c=lambda h:"#"+h
plt.rcParams.update({"font.size":11,"axes.edgecolor":"#D5D9E0","axes.labelcolor":c(GREY),"xtick.color":c(GREY),"ytick.color":c(GREY),
  "axes.grid":True,"grid.color":"#DDE1E8","grid.linewidth":0.8,"axes.spines.top":False,"axes.spines.right":False})
W,H=1738/200,680/200
# Fig A: reasons asymmetry, referable DR
fig,axs=plt.subplots(1,2,figsize=(W,H),dpi=200,gridspec_kw={"width_ratios":[1.45,1]})
ax=axs[0]; x=np.arange(3); lab=["weak","moderate","strong"]
sup=[48.1,44.7,50.0]; ns=[314,38,20]; opp=[43.5,17.3,8.3]; no=[483,173,96]
ax.plot(x,sup,color=c(NAVY),lw=2.4,marker="o",ms=8,label="lesions support the referral")
ax.plot(x,opp,color=c(ORANGE),lw=2.4,marker="o",ms=8,label="lesions oppose (sparse lesions)")
for xi,v,n in zip(x,sup,ns): ax.text(xi,v+3,f"{v:.0f}%",ha="center",fontsize=9.5,color=c(NAVY),fontweight="bold")
for xi,v,n,(dx,dy,ha) in zip(x,opp,no,[(-0.08,-2,"right"),(0.07,-6,"left"),(0.07,-5,"left")]): ax.text(xi+dx,v+dy,f"{v:.0f}%",ha=ha,fontsize=9.5,color=c(ORANGE),fontweight="bold")
ax.scatter([2],[20.0],marker="D",s=55,color=c(GREY),zorder=4); ax.plot([2,2],[8.3,20.0],color=c(GREY),ls=":",lw=1.5)
ax.text(2.05,27,"expected from AI confidence: 20%",fontsize=9,ha="right",color=c(GREY))
ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_xlim(-0.35,2.4); ax.set_ylim(0,72); ax.set_xlabel("strength of the reason (distance from the lesion cut-off)",fontsize=10)
ax.set_ylabel("AI referral calls that were correct (%)",fontsize=10); ax.legend(frameon=False,fontsize=9,loc="upper left")
ax.set_title("AI says referable",loc="left",fontweight="bold",fontsize=13,color="#1F2937")
ax=axs[1]; g=["AI says\nreferable","AI says\nnot referable"]; s=[47.8,99.6]; o=[33.0,99.3]; xx=np.arange(2)
ax.bar(xx-0.2,s,0.38,color=c(NAVY),label="support"); ax.bar(xx+0.2,o,0.38,color=c(ORANGE),label="oppose")
for xi,a,b in zip(xx,s,o): ax.text(xi-0.2,a+2,f"{a:.0f}%",ha="center",fontsize=9,color=c(NAVY),fontweight="bold"); ax.text(xi+0.2,b+2,f"{b:.0f}%",ha="center",fontsize=9,color=c(ORANGE),fontweight="bold")
ax.set_xticks(xx); ax.set_xticklabels(g,fontsize=9.5); ax.set_ylim(0,115); ax.grid(axis="x",visible=False); ax.legend(frameon=False,fontsize=9,loc="upper left")
ax.set_ylabel("AI calls that were correct (%)",fontsize=10); ax.set_title("Overall",loc="left",fontweight="bold",fontsize=13,color="#1F2937")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "dr_reason_asymmetry.png"),facecolor="white"); plt.close()
# Fig B: missed eyes
fig,axs=plt.subplots(1,2,figsize=(W,H),dpi=200,gridspec_kw={"width_ratios":[1.2,1]})
ax=axs[0]; grp=["Referable DR\n(59 missed)","Any DR\n(144 missed)"]; pres=[0.72,5.76]; exp=[0.45,1.00]; absn=[0.40,0.83]; xx=np.arange(2); w=0.26
ax.bar(xx-w,absn,w,color=c(GREY),label="lesions absent"); ax.bar(xx,exp,w,color=c(GREY),alpha=0.45,label="expected from AI confidence"); ax.bar(xx+w,pres,w,color=c(ORANGE),label="lesions present")
for xi,a,e_,p in zip(xx,absn,exp,pres):
    for dx,v,col in ((-w,a,GREY),(0,e_,GREY),(w,p,ORANGE)): ax.text(xi+dx,v+0.15,f"{v:.1f}%",ha="center",fontsize=9,color=c(col),fontweight="bold" if col==ORANGE else None)
ax.set_xticks(xx); ax.set_xticklabels(grp,fontsize=10); ax.set_ylim(0,7.2); ax.grid(axis="x",visible=False); ax.set_ylabel("AI 'no' calls that were missed DR (%)",fontsize=10)
ax.legend(frameon=False,fontsize=8.5,loc="upper left"); ax.set_title("Lesions behind an AI 'no'",loc="left",fontweight="bold",fontsize=13,color="#1F2937")
ax=axs[1]; cats=["Grade 2,\nmild on Scottish scale","Grade 2,\nmoderate on Scottish scale","Grade 2,\nsevere","Grade 4\n(proliferative)"]; vals=[33,17,1,8]
y=np.arange(4)[::-1]; ax.barh(y,vals,color=[c(NAVY),c(GREY),c(GREY),c(ORANGE)],height=0.6)
for yi,v in zip(y,vals): ax.text(v+0.6,yi,str(v),va="center",fontsize=9.5,color="#1F2937",fontweight="bold")
ax.text(8+3.5,y[-1],"5 of 8 with laser scars",va="center",fontsize=9,color=c(ORANGE))
ax.set_yticks(y); ax.set_yticklabels(cats,fontsize=8.5); ax.set_xlim(0,40); ax.grid(axis="y",visible=False); ax.set_xlabel("missed referable eyes",fontsize=10)
ax.set_title("Who was missed (59 eyes)",loc="left",fontweight="bold",fontsize=13,color="#1F2937")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "dr_missed_eyes.png"),facecolor="white"); plt.close()
# Fig C: measurement enhancement before/after
fig,axs=plt.subplots(1,2,figsize=(W,H),dpi=200,gridspec_kw={"width_ratios":[1,1.25]})
ax=axs[0]; les=["haemor-\nrhage","hard\nexudate","micro-\naneurysm"]; bef=[95,97,100]; aft=[18,37,98.5]; xx=np.arange(3)
ax.bar(xx-0.2,bef,0.38,color=c(GREY),label="before"); ax.bar(xx+0.2,aft,0.38,color=c(NAVY),label="after")
for xi,a,b in zip(xx,bef,aft): ax.text(xi-0.2,a+2,f"{a:.0f}%",ha="center",fontsize=9,color=c(GREY)); ax.text(xi+0.2,b+2,f"{b:.0f}%",ha="center",fontsize=9,color=c(NAVY),fontweight="bold")
ax.set_xticks(xx); ax.set_xticklabels(les,fontsize=9.5); ax.set_ylim(0,130); ax.set_yticks([0,20,40,60,80,100]); ax.grid(axis="x",visible=False); ax.legend(frameon=False,fontsize=9,loc="upper center",ncol=2,bbox_to_anchor=(0.5,1.0))
ax.set_ylabel("normal eyes with the lesion detected (%)",fontsize=10); ax.set_title("False lesions in normal eyes",loc="left",fontweight="bold",fontsize=12.5,color="#1F2937")
ax=axs[1]; m=["opposing-reason\nvalidity (pp)","false\nreassurance (%)","error correlation\nwith the AI, Φ ×100"]; b0=[14.9,27.8,19.1]; a0=[29.8,59.7,30.4]; yy=np.arange(3)[::-1]
good=[True,False,False]
for yi,b,a,gd in zip(yy,b0,a0,good):
    ax.plot([b,a],[yi,yi],color=c(GREY),lw=2,zorder=1); ax.scatter([b],[yi],s=60,color=c(GREY),zorder=2); ax.scatter([a],[yi],s=70,color=c(TEAL) if gd else c(ORANGE),zorder=3)
    ax.text(b-1.5,yi+0.18,f"{b:.0f}",ha="right",fontsize=9,color=c(GREY)); ax.text(a+1.5,yi+0.18,f"{a:.0f}",ha="left",fontsize=9.5,fontweight="bold",color=c(TEAL) if gd else c(ORANGE))
ax.set_yticks(yy); ax.set_yticklabels(m,fontsize=9); ax.set_xlim(0,72); ax.set_ylim(-0.6,2.6); ax.grid(axis="y",visible=False); ax.set_xlabel("before (grey) → after",fontsize=10)
ax.set_title("Better doubt, but fails with the AI",loc="left",fontweight="bold",fontsize=12.5,color="#1F2937")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "dr_measurement_enhancement.png"),facecolor="white"); plt.close(); print("ok")
