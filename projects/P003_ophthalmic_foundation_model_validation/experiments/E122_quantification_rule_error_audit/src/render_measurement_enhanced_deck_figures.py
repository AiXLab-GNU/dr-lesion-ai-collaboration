"""E122 deck figures (concept deck DR slides 14-16): reasons behind AI referrals, lesions behind missed referable eyes,
measurement accuracy and independence. Numbers from run v03_measurement_enhanced (confirmation half; FN both halves).

Usage: render_measurement_enhanced_deck_figures.py <out_dir>
"""
import os, sys
OUT = sys.argv[1]
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
NAVY,ORANGE,TEAL,GREY="1F3A68","C2410C","0F766E","64748B"; c=lambda h:"#"+h
plt.rcParams.update({"font.size":11,"axes.edgecolor":"#D5D9E0","axes.labelcolor":c(GREY),"xtick.color":c(GREY),"ytick.color":c(GREY),
  "axes.grid":True,"grid.color":"#DDE1E8","grid.linewidth":0.8,"axes.spines.top":False,"axes.spines.right":False})
W,H=1738/200,680/200
# Fig 1: AI referable eyes by lesion evidence (single axis)
fig,axs=plt.subplots(1,2,figsize=(W,H),dpi=200,gridspec_kw={"width_ratios":[1.6,1]})
ax=axs[0]; cats=["no lesions\n(oppose)","1 lesion type\n(support)","2+ lesion types\n(strong support)"]; acc=[17.1,32.8,55.8]; n=[339,305,480]; exp=[24.0,None,48.1]
x=np.arange(3); ax.bar(x,acc,0.55,color=[c(ORANGE),c(NAVY),c(NAVY)],alpha=1)
for xi,a,ni in zip(x,acc,n): ax.text(xi,a+2,f"{a:.0f}%",ha="center",fontsize=10.5,fontweight="bold",color=c(ORANGE) if xi==0 else c(NAVY)); ax.text(xi,2.5,f"n={ni}",ha="center",fontsize=8.5,color="white")
for xi,e_ in zip(x,exp):
    if e_ is not None: ax.plot([xi-0.36,xi+0.36],[e_,e_],color=c(GREY),lw=2.2,ls=(0,(2,1.5)))
ax.text(-0.45,25.5,"expected from\nAI confidence 24%",fontsize=8.5,color=c(GREY),ha="left",va="bottom")
ax.text(2.33,49.6,"expected 48%",fontsize=8.5,color=c(GREY),ha="left",va="bottom")
ax.axhline(37.9,color=c(GREY),lw=1,ls=":"); ax.text(-0.42,39.2,"all AI referrals 38%",fontsize=8.5,color=c(GREY))
ax.set_xticks(x); ax.set_xticklabels(cats,fontsize=9.5); ax.set_xlim(-0.5,2.95); ax.set_ylim(0,68); ax.grid(axis="x",visible=False)
ax.set_ylabel("AI referral calls that were correct (%)",fontsize=10); ax.set_title("AI says referable: lesion evidence",loc="left",fontweight="bold",fontsize=13,color="#1F2937")
ax=axs[1]; ax.bar([0,1],[99.62,99.34],0.55,color=[c(NAVY),c(ORANGE)])
for xi,v in zip([0,1],[99.62,99.34]): ax.text(xi,v+1.5,f"{v:.1f}%",ha="center",fontsize=10,fontweight="bold",color=c(NAVY) if xi==0 else c(ORANGE))
ax.set_xticks([0,1]); ax.set_xticklabels(["no lesions\n(support)","lesions\n(oppose)"],fontsize=9.5); ax.set_ylim(0,112); ax.grid(axis="x",visible=False)
ax.set_ylabel("AI calls that were correct (%)",fontsize=10); ax.set_title("AI says not referable",loc="left",fontweight="bold",fontsize=13,color="#1F2937")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "dr_v03_reasons.png"),facecolor="white"); plt.close()
# Fig 2: missed eyes
fig,axs=plt.subplots(1,2,figsize=(W,H),dpi=200,gridspec_kw={"width_ratios":[1,1.15]})
ax=axs[0]; lab=["lesions\nabsent","expected from\nAI confidence","lesions\npresent"]; v=[0.35,0.48,0.76]; cols=[c(GREY),"#B8BFCA",c(ORANGE)]
ax.bar(range(3),v,0.55,color=cols)
for i,val in enumerate(v): ax.text(i,val+0.03,f"{val:.2f}%",ha="center",fontsize=10,fontweight="bold" if i==2 else None,color=c(ORANGE) if i==2 else c(GREY))
ax.text(2,0.97,"18 of 59 missed eyes",ha="center",fontsize=9,color=c(ORANGE))
ax.set_xticks(range(3)); ax.set_xticklabels(lab,fontsize=9.5); ax.set_ylim(0,1.15); ax.grid(axis="x",visible=False); ax.set_ylabel("AI 'not referable' calls that were missed (%)",fontsize=9.5)
ax.set_title("Lesions behind an AI 'no'",loc="left",fontweight="bold",fontsize=13,color="#1F2937")
ax=axs[1]; cats=["Grade 2,\nmild on Scottish scale","Grade 2,\nmoderate on Scottish scale","Grade 2,\nsevere","Grade 4\n(proliferative)"]; vals=[33,17,1,8]
y=np.arange(4)[::-1]; ax.barh(y,vals,color=[c(NAVY),c(GREY),c(GREY),c(ORANGE)],height=0.6)
for yi,val in zip(y,vals): ax.text(val+0.6,yi,str(val),va="center",fontsize=9.5,color="#1F2937",fontweight="bold")
ax.text(8+3.5,y[-1],"5 of 8 with laser scars",va="center",fontsize=9,color=c(ORANGE))
ax.set_yticks(y); ax.set_yticklabels(cats,fontsize=8.5); ax.set_xlim(0,40); ax.grid(axis="y",visible=False); ax.set_xlabel("missed referable eyes",fontsize=10)
ax.set_title("Who was missed (59 eyes)",loc="left",fontweight="bold",fontsize=13,color="#1F2937")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "dr_v03_missed.png"),facecolor="white"); plt.close()
# Fig 3: measurement accuracy and independence
fig,axs=plt.subplots(1,2,figsize=(W,H),dpi=200,gridspec_kw={"width_ratios":[1,1.2]})
ax=axs[0]; les=["haemor-\nrhage","hard\nexudate","cotton-\nwool spot","micro-\naneurysm"]; v=[18,37,21,98.5]
ax.bar(range(4),v,0.55,color=[c(NAVY),c(NAVY),c(NAVY),c(GREY)])
for i,val in enumerate(v): ax.text(i,val+2,f"{val:.0f}%",ha="center",fontsize=10,fontweight="bold",color=c(NAVY) if i<3 else c(GREY))
ax.set_xticks(range(4)); ax.set_xticklabels(les,fontsize=9.5); ax.set_ylim(0,112); ax.grid(axis="x",visible=False)
ax.set_ylabel("normal eyes with the lesion detected (%)",fontsize=10); ax.set_title("Lesions found in normal eyes",loc="left",fontweight="bold",fontsize=12.5,color="#1F2937")
ax=axs[1]; s=[0,0.25,0.5,1,2]; val=[29.8,29.6,29.2,25.6,20.5]
ax.plot(s,val,color=c(TEAL),lw=2.4,marker="o",ms=7)
for xi,yi in zip(s,val): ax.text(xi,yi+1.2,f"{yi:.0f}",ha="center",fontsize=9,color=c(TEAL))
ax.set_xlabel("noise added to the lesion counts (× SD in normal eyes)",fontsize=10); ax.set_ylabel("opposing-reason validity (pp)",fontsize=10); ax.set_ylim(0,38); ax.set_xticks([0,0.5,1,2])
ax.text(0.0,4,"to watch: error overlap with the AI Φ 0.30\nfalse reassurance 60%",fontsize=9,color=c(ORANGE),ha="left")
ax.set_title("Less accurate counts, weaker reasons",loc="left",fontweight="bold",fontsize=12.5,color="#1F2937")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "dr_v03_measurement.png"),facecolor="white"); plt.close(); print("ok")
