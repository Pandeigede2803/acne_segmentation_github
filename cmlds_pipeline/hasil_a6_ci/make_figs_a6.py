import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT="/Users/macbookprom1/Kuliahs2/dataset-acne/acne_segmentation_github/cmlds_pipeline/"
d=json.load(open(OUT+"hasil_a6_ci/pooled_results.json"))
d["comparisons"].update(json.load(open(OUT+"hasil_a6_ci/pooled_results_pasangan_tambahan.json"))["comparisons"])
BLUE,RED="#1f4e79","#b0002a"
# --- Gambar 4.1
plt.rcParams["font.family"]="serif"
fig,ax=plt.subplots(figsize=(8.6,5.0))
for i,v in enumerate(["A0","A1","A2","A3","A4","A5","A6"]):
    a=d["results"][v+"_s42"]["pooled"]["accuracy"]
    print(v,a)
    pt=a.get("point",a.get("value",a.get("mean")))
    lo,hi=a["lo"],a["hi"]
    ax.errorbar(i,pt*100,yerr=[[ (pt-lo)*100],[(hi-pt)*100]],fmt="o",color=BLUE,capsize=5,lw=2)
    ax.text(i+0.12,pt*100,f"{pt*100:.1f}",va="center",fontsize=11)
ax.set_xticks(range(7)); ax.set_xticklabels(["A0","A1","A2","A3","A4","A5","A6*"])
ax.set_ylim(72,83); ax.set_xlim(-0.5,6.6)
ax.set_ylabel("Akurasi pooled (%)",fontsize=12)
ax.set_xlabel("Varian (n = 1.204 citra, seed 42, CI 95% bootstrap per grup duplikat; *A6 dijalankan pasca-hoc)",fontsize=10)
ax.grid(axis="y",ls=":",color="#ccc")
fig.tight_layout(); fig.savefig(OUT+"Gambar_4_1_Akurasi_Pooled_A6.png",dpi=200); plt.close(fig)
# --- Gambar 4.2
pairs=[("A1:A0","A1 − A0 (segmentasi)"),("A2:A1","A2 − A1 (penghitungan)"),("A2:A0","A2 − A0 (gabungan)"),
("A3:A2","A3 − A2 (LDS-count)"),("A4:A3","A4 − A3 (CM-LDS)"),("A5:A4","A5 − A4 (AMFM)"),("A5:A2","A5 − A2"),
("A6:A2","A6 − A2 (AMFM, one-hot)"),("A6:A5","A6 − A5 (label, dengan AMFM)")]
fig,ax=plt.subplots(figsize=(9.6,5.6))
n=len(pairs)
for j,(k,lab) in enumerate(pairs):
    c=d["comparisons"][k]["accuracy"]
    y=n-1-j; col=RED if c["excludes_zero"] else BLUE
    ax.plot([c["lo"]*100,c["hi"]*100],[y,y],color=col,lw=2.5)
    ax.plot(c["diff"]*100,y,"o",color=col,ms=8)
    ax.text(7.2,y,f"{c['diff']*100:+.1f} [{c['lo']*100:+.1f}, {c['hi']*100:+.1f}]",va="center",fontsize=10)
ax.axvline(0,color="k",ls="--",lw=1.3)
ax.set_yticks(range(n)); ax.set_yticklabels([l for _,l in pairs][::-1],fontsize=11)
ax.set_xlim(-7,7); ax.set_xlabel("Selisih akurasi (poin persentase)",fontsize=12)
ax.grid(axis="x",ls=":",color="#ccc")
fig.tight_layout(); fig.subplots_adjust(right=0.74); fig.savefig(OUT+"Gambar_4_2_Selisih_Berpasangan_A6.png",dpi=200); plt.close(fig)
# --- Confusion A6
plt.rcParams["font.family"]="DejaVu Sans"
M=np.array([[422,63,2,0],[105,430,41,0],[1,19,98,4],[0,3,10,6]])
P=M/M.sum(1,keepdims=True)
fig,ax=plt.subplots(figsize=(6.4,5.2))
ax.imshow(P,cmap="Blues",vmin=0,vmax=1)
for i in range(4):
    for j in range(4):
        ax.text(j,i,f"{M[i,j]}\n{P[i,j]*100:.0f}%",ha="center",va="center",color="white" if P[i,j]>0.5 else "black",fontsize=11)
ax.set_xticks(range(4)); ax.set_yticks(range(4)); ax.set_xticklabels([f"L{i}" for i in range(4)]); ax.set_yticklabels([f"L{i}" for i in range(4)])
ax.set_xlabel("Prediksi"); ax.set_ylabel("Label asli")
ax.set_title(f"A6 (one-hot + AMFM) · akurasi {np.trace(M)/M.sum()*100:.1f}%",fontsize=11)
fig.tight_layout(); fig.savefig(OUT+"Gambar_4_Confusion_A6.png",dpi=150); plt.close(fig)
print("ok")
