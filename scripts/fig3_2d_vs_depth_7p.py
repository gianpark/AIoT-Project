"""Figure 3 (11/29): 2D 특징 대 깊이 유래 특징, 7명 LOPO, 5클래스. 값은 experiments/rf_2d_baseline_7p.md."""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'hatch.linewidth':0.8})
cls=['turtle\nneck','forward','lean\nback','bad\nposture','normal','Macro-F1\n(mean of 7)']
d2n=[0.35,0.37,0.60,0.49,0.16,0.346]; d2c=[0.49,0.41,0.60,0.54,0.65,0.524]
dpn=[0.76,0.54,0.84,0.63,0.44,0.634]; dpc=[0.74,0.64,0.93,0.67,0.87,0.720]
S=[('2D, no calibration',d2n,'#E69F00','////'),('2D, calibration',d2c,'#B35900',''),
   ('Depth-derived, no calibration',dpn,'#56B4E9','////'),('Depth-derived, calibration',dpc,'#0050A0','')]
x=np.arange(len(cls)).astype(float); x[-1]+=0.5
w=0.19
fig,ax=plt.subplots(figsize=(7.0,3.0),dpi=300)
for k,(lab,v,c,h) in enumerate(S):
    ax.bar(x+(k-1.5)*w,v,w*0.9,color=c if not h else 'white',edgecolor=c,hatch=h,linewidth=1.0,label=lab)
ax.set_xticks(x); ax.set_xticklabels(cls)
ax.set_ylim(0,1); ax.set_ylabel('F1'); ax.set_yticks([0,0.25,0.5,0.75,1.0])
ax.grid(axis='y',color='#dddddd',linewidth=0.6); ax.set_axisbelow(True)
for s in ('top','right'): ax.spines[s].set_visible(False)
ax.axvline(x[-2]+0.75,color='#999999',linewidth=0.6,linestyle=':')
ax.legend(ncol=4,fontsize=7.5,frameon=False,loc='upper center',bbox_to_anchor=(0.5,1.13),handlelength=1.6,columnspacing=1.0)
fig.tight_layout(); fig.savefig('fig3_2d_vs_depth_7p.png',dpi=300)
