from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from clean import HERE,INVENTORY
def main():
    fig,ax=plt.subplots(figsize=(8.6,4.1),layout='constrained')
    rows=[]
    for _,key,_ in sorted(INVENTORY)[:3]:
        d=HERE/Path(key).stem
        r=json.loads((d/'results.json').read_text()); c=json.loads((d/'combined.json').read_text())
        rows.append((r['subject'],r['validation'],r['metrics']['baseline']['bacc'],r['metrics']['selected']['bacc'],c['prior_alone']['bacc'],c['combined']['bacc']))
    for j,(label,color,marker) in enumerate([('Whole second','#737373','o'),('Training-selected neural','#147891','s'),('Task prior','#a95821','^'),('Prior + neural','#483780','D')]):
        ax.scatter([i+(j-1.5)*.13 for i in range(len(rows))],[r[2+j] for r in rows],s=55,color=color,marker=marker,label=label,zorder=3)
    ax.axhline(.50,color='#999999',linestyle='--',linewidth=.8)
    ax.set_xticks(range(len(rows)),[f'{r[0]}\n{r[1]} validation trials' for r in rows]);ax.set_ylim(.45,.9)
    ax.set_ylabel('Balanced accuracy');ax.grid(axis='y',alpha=.15)
    ax.set_title('Choice decoding on three recorded mice',loc='left',fontweight='bold')
    ax.legend(ncol=2,frameon=False,loc='upper left');ax.spines[['right','top']].set_visible(False)
    fig.savefig(HERE/'choice-decoding.png',dpi=170)
if __name__=='__main__':main()
