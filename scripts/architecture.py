"""Publication-sized vector layout rendered to a standalone PNG."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def make():
    out=Path('results/cic'); out.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(10,5))
    ax.set(xlim=(0,10),ylim=(0,5));ax.axis('off')
    boxes=[(0.3,3.4,2.5,1,'CIC CSV subset\nChronological split'),
           (3.6,3.4,2.5,1,'Fit-only preprocessing\nGraph + standardization'),
           (6.9,3.4,2.5,1,'Graph encoder\nLatent linear dynamics'),
           (6.9,1.5,2.5,1,'Detection\nReconstruction + evolution'),
           (3.6,1.5,2.5,1,'Spectral warning\nRolling ridge + matching'),
           (0.3,1.5,2.5,1,'Localization\nResidual modal ranking'),
           (2.5,.05,5,0.75,'Offline replay · frozen thresholds · exported evidence')]
    for x,y,w,h,text in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.04',facecolor='#eef5f5',edgecolor='#006d77',lw=1.2))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=10)
    for a,b in [((2.85,3.9),(3.5,3.9)),((6.15,3.9),(6.8,3.9)),((8.15,3.35),(8.15,2.6)),
                ((6.85,2),(6.2,2)),((3.55,2),(2.9,2)),((1.55,1.45),(2.6,.85)),((8.15,1.45),(7.4,.85))]:
        ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',color='#3e596c',lw=1.4))
    ax.text(5,4.8,'DETECTION – WARNING – LOCALIZATION',ha='center',fontsize=14,fontweight='bold',color='#17364a')
    fig.savefig(out/'architecture.png',dpi=180,bbox_inches='tight');plt.close(fig)


if __name__=='__main__':make()
