"""Paper figure drawn from final real-data result files."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
study=HERE.parent/'reliability'
cohort=[json.loads((study/(Path(key).stem+'.json')).read_text())
        for _,key,_ in json.loads((study/'selected.json').read_text())]
probes=json.loads((HERE/'eval_attenuation.json').read_text())
measured=sorted([r for r in probes if r['status']=='screened'],key=lambda r:r['best'])
events=json.loads((HERE/'trial_voltage.json').read_text())
fig,axes=plt.subplots(1,3,figsize=(11,3.45),layout='constrained')
fig.set_facecolor('white')
a,b,c=axes
labels=['Confidence','Block disagreement','Combined']
for mouse,marker,color,off in zip(cohort,['o','s'],['#00755b','#91592c'],[-.06,.06]):
    scores=[mouse['results'][k]['auc'] for k in ['confidence','prior_opposition','augmented']]
    a.scatter(scores,np.arange(3)+off,marker=marker,c=color,label=mouse['subject'])
a.axvline(.5,color='#999',lw=.8,ls='--')
a.set(yticks=range(3),yticklabels=labels,ylim=(2.5,-.5),xlim=(.4,1),xlabel='Error-ranking AUROC',title='a   Decoder error warnings')
a.legend(frameon=False,fontsize=8,loc='lower right')
b.scatter(range(1,len(measured)+1),[r['best'] for r in measured],s=15,color='#00755b')
b.axhline(.2,color='#91592c',ls='--',label='Severe attenuation criterion')
b.set(xlabel='Evaluable probe, ranked',ylim=(0,1.05),title='b   AP amplitude screen')
b.set_ylabel('Lowest observed group maximum\n(relative to channel median)')
b.legend(frameon=False,fontsize=8,loc='lower right')
p=events[0];t=p['trials'][0];samples=t['trace']['adc_counts']
c.plot(np.arange(len(samples))*1000/p['sample_rate_hz'],samples,color='#20515b',lw=.85)
c.set(xlabel='Time from clip start (ms)',ylabel='Raw AP (ADC counts)',title='c   Native electrode samples')
c.text(.02,.97,f"{p['subject']} · trial {t['trial']} · site {t['trace']['raw_site']}",transform=c.transAxes,va='top',fontsize=8)
for ax in axes:
    ax.spines[['top','right']].set_visible(False);ax.tick_params(labelsize=8);ax.title.set_fontsize(11)
fig.savefig(HERE/'paper-audit.pdf')
fig.savefig(HERE/'paper-audit.png',dpi=200)
