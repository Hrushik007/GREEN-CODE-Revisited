import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '..'))
import json, sys, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
out=sys.argv[1]
D=json.load(open(f'{GC_ROOT}/rq1_rq2_diagnostics/out/diagnostics.json'))['domains']
DOMS=['java_xglue','java_csn','javascript_csn','go_csn']
NICE={'java_xglue':'Java (CodeXGLUE)','java_csn':'Java (CSN)','javascript_csn':'JavaScript (CSN)','go_csn':'Go (CSN)'}
INK,INK2,GRID='#0b0b0b','#52514e','#e4e3df'
plt.rcParams.update({'font.size':10,'axes.edgecolor':INK2,'xtick.color':INK2,'ytick.color':INK2,'axes.spines.top':False,
 'axes.spines.right':False,'axes.grid':True,'grid.color':GRID,'grid.linewidth':0.8,'axes.axisbelow':True})
fig,axs=plt.subplots(1,4,figsize=(13,3.5))
for ax,d in zip(axs,DOMS):
    P=D[d]['policies']
    fx=[P[k] for k in ['fixed_L3','fixed_L13','fixed_L23','fixed_L27','full']]
    ax.plot([p['mean_layers'] for p in fx],[p['acc'] for p in fx],color='#9a9893',lw=1.5,ls='-',zorder=1,label='fixed exits (layers 3, 13, 23, 27, full)')
    cm=[v for k,v in P.items() if k.startswith('conf_compute')][0]
    ca=[v for k,v in P.items() if k.startswith('conf_agree90(')][0]
    pts=[('agent_T0.9',"GREEN-CODE agent ($T=0.9$)",'o','#c0392b',60),('fixed_L3','fixed exit at layer 3','s','#52514e',55),
         ('oracle_agree_final','oracle: first exit agreeing with final layer','*','#1b8a5a',170),('full','full model','D','#2a78d6',50)]
    for k,lab,mk,c,s in pts:
        ax.scatter(P[k]['mean_layers'],P[k]['acc'],marker=mk,s=s,color=c,edgecolor=INK,lw=0.6,zorder=3,label=lab)
    ax.scatter(ca['mean_layers'],ca['acc'],marker='^',s=60,color='white',edgecolor=INK,lw=1.1,zorder=3,label='confidence rule, Java-calibrated (90 % agreement)')
    ax.scatter(cm['mean_layers'],cm['acc'],marker='v',s=60,color='white',edgecolor=INK,lw=1.1,zorder=3,label='confidence rule, compute-matched on Java')
    ax.set_title(NICE[d],fontsize=10); ax.set_xlabel('Mean layers executed (of 32)'); ax.set_xlim(0,34)
axs[0].set_ylabel('Token accuracy (teacher-forced)')
h,l=axs[0].get_legend_handles_labels()
fig.legend(h,l,loc='lower center',ncol=3,frameon=False,fontsize=9,bbox_to_anchor=(0.5,-0.01))
fig.tight_layout(rect=(0,0.13,1,1)); fig.savefig(out,dpi=200)
