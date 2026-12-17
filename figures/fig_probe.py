import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '..'))
import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT=_gc_os.environ.get('FIG_OUT', f'{GC_ROOT}/figures/out'); _gc_os.makedirs(OUT, exist_ok=True)
R=json.load(open(f'{GC_ROOT}/rq1_rq2_diagnostics/out/diagnostics.json'))['domains']
P=json.load(open(_gc_os.path.join(_gc_os.path.dirname(__file__), 'probe_results.json'))); X=json.load(open(_gc_os.path.join(_gc_os.path.dirname(__file__), 'probe_transfer.json')))
DOMS=['java_xglue','java_csn','javascript_csn','go_csn']
NICE={'java_xglue':'Java (CodeXGLUE)','java_csn':'Java (CSN)','javascript_csn':'JavaScript (CSN)','go_csn':'Go (CSN)'}
INK,INK2,GRID='#0b0b0b','#52514e','#e4e3df'
plt.rcParams.update({'font.size':10,'axes.edgecolor':INK2,'xtick.color':INK2,'ytick.color':INK2,'axes.spines.top':False,
 'axes.spines.right':False,'axes.grid':True,'grid.color':GRID,'grid.linewidth':0.8,'axes.axisbelow':True})
ex=[3,5,7,9,11,13,15,19,23,27]
fig,axs=plt.subplots(1,4,figsize=(13,3.4),sharey=True)
for ax,d in zip(axs,DOMS):
    A=R[d]['agent_auc_per_layer']
    ax.plot(ex,[A[str(l)]['agent_vs_correct'] for l in ex],'-o',ms=3.5,lw=1.8,color='#c0392b',label="agent's exit probability")
    ax.plot(ex,[A[str(l)]['conf_vs_correct'] for l in ex],'--s',ms=3.5,lw=1.5,color='#2a78d6',label='softmax confidence')
    ax.plot(ex,[r['probe'] for r in P[d]],'-^',ms=3.5,lw=1.5,color='#1b8a5a',label="linear probe on agent's input (same domain)")
    if d in X: ax.plot(ex,X[d],':D',ms=3,lw=1.5,color='#7d3c98',label="linear probe trained on Java (CodeXGLUE)")
    ax.axhline(0.5,color=INK2,lw=0.8); ax.set_title(NICE[d],fontsize=10); ax.set_xlabel('Exit layer'); ax.set_ylim(0.45,1.0)
axs[0].set_ylabel('AUC for "exit is correct"')
h1,l1=axs[1].get_legend_handles_labels()
fig.legend(h1,l1,loc='lower center',ncol=4,frameon=False,fontsize=9,bbox_to_anchor=(0.5,-0.02))
fig.tight_layout(rect=(0,0.08,1,1)); fig.savefig(f'{OUT}/d3_signal_auc_probe.png',dpi=200)
