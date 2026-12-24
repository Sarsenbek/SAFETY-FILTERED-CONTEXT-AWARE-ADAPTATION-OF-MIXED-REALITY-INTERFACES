import numpy as np, pandas as pd, matplotlib, sys
matplotlib.use("Agg")
import matplotlib.pyplot as plt
src,dst=sys.argv[1],sys.argv[2]
plt.rcParams['font.family']='DejaVu Serif'
df=pd.read_csv(src)
cols=["Safe-ML - Rules-only","Hybrid - Safe-ML","Hybrid - Model-only"]
base=df.iloc[0][cols].astype(float); body=df.iloc[1:].reset_index(drop=True)
delta=body[cols].astype(float)-base
dev=delta/delta.abs().max()
M=np.vstack([np.zeros((1,3)),dev.to_numpy()])
names={"text_size":"Text size","visual_density":"Visual density","audio_level":"Audio level","haptic_intensity":"Haptic intensity","motion_intensity":"Motion intensity","caption_density":"Caption density","redundancy":"Multimodal redundancy"}
lab=["Baseline"]+[names[p.rsplit(" ",1)[0]]+" "+p.rsplit(" ",1)[1].replace("-","−") for p in body["Profile"]]
fig,ax=plt.subplots(figsize=(7.4,5.0))
im=ax.imshow(M,cmap="PuOr",vmin=-1,vmax=1,aspect="auto")
ax.set_xticks(range(3)); ax.set_xticklabels([c.replace(" - "," − ") for c in cols],fontsize=8); ax.xaxis.tick_top()
ax.set_yticks(range(len(lab))); ax.set_yticklabels(lab,fontsize=8.5)
vals=np.vstack([base.to_numpy()[None,:],body[cols].to_numpy()])
for i in range(len(lab)):
    for j in range(3):
        ax.text(j,i,f"{vals[i,j]:.6f}".replace("-","−"),ha="center",va="center",fontsize=8,fontweight="bold" if i==0 else None,color="white" if abs(M[i,j])>0.55 else "black")
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
for x in (0.5,1.5): ax.axvline(x,color="white",lw=2)
for y in np.arange(.5,len(lab)-.5,1): ax.axhline(y,color="white",lw=2)
ax.axhline(0.5,color="black",lw=1.2)
cb=fig.colorbar(im,ax=ax,shrink=0.75,pad=0.02,ticks=[-1,0,1]); cb.ax.set_yticklabels(["lower","baseline","higher"],fontsize=9)
cb.set_label("Deviation from baseline (scaled within column)",fontsize=8.5)
fig.subplots_adjust(left=0.27,right=0.9,top=0.93,bottom=0.03)
fig.savefig(dst,dpi=300); print('ok')
