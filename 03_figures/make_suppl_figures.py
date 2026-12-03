import numpy as np, pandas as pd, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.special import logit, expit
import statsmodels.api as sm
from sklearn.model_selection import StratifiedKFold
import os
# Working directory holding the inputs (all_test_pred.csv, wf_comparison_out/, coef_review_out/);
# set AOSD_WORKDIR or run from that directory. Figures are written to <workdir>/figures/.
W=os.path.join(os.environ.get('AOSD_WORKDIR', os.getcwd()), ''); O=W+'figures/'; os.makedirs(O, exist_ok=True)
mpl.rcParams.update({'font.family':'Liberation Sans','font.size':7,'axes.linewidth':0.6,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'xtick.major.size':2.5,'ytick.major.size':2.5})
CM=1/2.54
OK={'glm':'#000000','lasso':'#0072B2','glmnet':'#56B4E9','ridge':'#009E73','rf':'#E69F00','svm':'#CC79A7'}
FAM={'glm':'Unpenalised LR','lasso':'Lasso','glmnet':'Elastic net','ridge':'Ridge','rf':'Random forest','svm':'SVM'}
WIN={'1':'1+3 mo','2':'1 mo','3':'3 mo'}
def lab(w):
    a,sc,k=w.split('_'); return f"{FAM[a]}, {WIN[k]}, {'O' if sc=='basic' else 'T'}"
order=[f"{a}_{sc}_{k}" for a in ['glm','lasso','glmnet','ridge','rf','svm'] for sc in ['basic','trans'] for k in ['1','2','3']]
def save(f,n): f.savefig(O+n+'.pdf'); f.savefig(O+n+'.png',dpi=300); plt.close(f)
def famlegend(fig,y=0.0,extra=None,ncol=None):
    h=[Line2D([0],[0],marker='o',color=OK[k],ls='',ms=4) for k in OK]; l=[FAM[k] for k in OK]
    if extra: h+=extra[0]; l+=extra[1]
    fig.legend(h,l,loc='lower center',ncol=ncol or len(l),fontsize=6,bbox_to_anchor=(0.5,y))
# S1 rank intervals
R=pd.read_csv(W+'wf_comparison_out/T3b_rank_stability_36.csv')
fig,axs=plt.subplots(1,3,figsize=(16.5*CM,13*CM),sharey=True); plt.subplots_adjust(left=0.22,right=0.99,top=0.94,bottom=0.12,wspace=0.08)
for ax,(m,t) in zip(axs,[('ROC','ROC-AUC'),('PR','Average precision'),('IPA_rc','IPA after recalibration')]):
    d=R[R.metric==m].set_index('wf_id').loc[order]
    y=np.arange(len(order))[::-1]
    for yi,(w,r) in zip(y,d.iterrows()):
        c=OK[w.split('_')[0]]; ax.plot([r.lo,r.hi],[yi,yi],color=c,lw=1); ax.plot(r.med,yi,'o',color=c,ms=3)
    ax.set_xlim(0.5,36.5); ax.set_xticks([1,10,20,30,36]); ax.invert_xaxis(); ax.set_title(t,fontsize=7); ax.set_xlabel('Rank among 36 (1 = best)')
axs[0].set_yticks(np.arange(len(order))[::-1]); axs[0].set_yticklabels([lab(w) for w in order],fontsize=5.4)
famlegend(fig)
save(fig,'SupplementaryFig1')
# S2 calibration curves all 36
P=pd.read_csv(W+'all_test_pred.csv',encoding='utf-8-sig')
def recal(p,y,nrep=50):
    lp=logit(p); acc=np.zeros_like(p)
    for k in range(nrep):
        out=np.zeros_like(p)
        for tr,te in StratifiedKFold(10,shuffle=True,random_state=k).split(lp,y):
            m=sm.GLM(y[tr],sm.add_constant(lp[tr]),family=sm.families.Binomial()).fit(); out[te]=m.predict(sm.add_constant(lp[te],has_constant='add'))
        acc+=out
    return np.clip(acc/nrep,1e-9,1-1e-9)
fig,axs=plt.subplots(6,6,figsize=(16.5*CM,18*CM),sharex=True,sharey=True); plt.subplots_adjust(left=0.08,right=0.99,top=0.97,bottom=0.08,wspace=0.12,hspace=0.32)
for ax,w in zip(axs.flat,order):
    d=P[P.wf_id==w].sort_values('row_test'); p=np.clip(d['.pred_1'].values.astype(float),1e-9,1-1e-9); y=d['ev.ou2'].values.astype(int)
    pr=recal(p,y); c=OK[w.split('_')[0]]
    for arr,ls in [(p,'-'),(pr,'--')]:
        m=sm.GLM(y,sm.add_constant(logit(arr)),family=sm.families.Binomial()).fit()
        q=np.quantile(arr,[0.025,0.975]); xs=np.linspace(np.log10(max(q[0],1e-6)),np.log10(q[1]),60)
        ax.plot(xs,np.log10(np.clip(expit(m.params[0]+m.params[1]*logit(10**xs)),1e-6,1)),color=c,ls=ls,lw=0.9)
    ax.plot([-6,0],[-6,0],color='#AAAAAA',lw=0.5); ax.set_xlim(-6,0); ax.set_ylim(-6,0)
    ax.set_title(lab(w),fontsize=4.8,pad=2); ax.tick_params(labelsize=4.8)
for ax in axs[-1]: ax.set_xticks([-6,-4,-2,0]); ax.set_xticklabels([r'$10^{-6}$',r'$10^{-4}$','0.01','1'])
for ax in axs[:,0]: ax.set_yticks([-6,-4,-2,0]); ax.set_yticklabels([r'$10^{-6}$',r'$10^{-4}$','0.01','1'])
fig.text(0.53,0.035,'Predicted risk',ha='center'); fig.text(0.01,0.52,'Observed risk',rotation=90,va='center')
fig.legend([Line2D([0],[0],color='#444444'),Line2D([0],[0],color='#444444',ls='--')],['Before recalibration','After recalibration'],loc='lower center',ncol=2,fontsize=6,bbox_to_anchor=(0.5,0.0))
save(fig,'SupplementaryFig2')
# S3 recalibration gain
T4=pd.read_csv(W+'wf_comparison_out/T4_recalibration_gain.csv').set_index('wf_id').loc[order]
T5=pd.read_csv(W+'wf_comparison_out/T5b_repeated_avg_metrics.csv').set_index('wf_id')
fig,axs=plt.subplots(1,2,figsize=(16.5*CM,13*CM),sharey=True); plt.subplots_adjust(left=0.22,right=0.99,top=0.94,bottom=0.12,wspace=0.08)
y=np.arange(len(order))[::-1]
for yi,w in zip(y,order):
    r=T4.loc[w]; c=OK[w.split('_')[0]]
    axs[0].plot([r.IPA_lo,r.IPA_hi],[yi,yi],color=c,lw=1); axs[0].plot(r.IPA,yi,'o',color=c,ms=3)
    axs[1].plot([r.IPA_rc_lo,r.IPA_rc_hi],[yi,yi],color=c,lw=1); axs[1].plot(T5.loc[w,'IPA_rc'],yi,'o',color=c,ms=3)
for ax,t in zip(axs,['IPA before recalibration','IPA after recalibration']): ax.axvline(0,color='#666666',lw=0.6,ls='--'); ax.set_title(t,fontsize=7); ax.set_xlabel('Index of prediction accuracy (95% CI)')
axs[0].set_yticks(y); axs[0].set_yticklabels([lab(w) for w in order],fontsize=5.4)
famlegend(fig); save(fig,'Extra_IPA_before_after_recalibration')  # not in the paper: values are in Supplementary Table 8
# S4 fold sensitivity
F=pd.read_csv(W+'wf_comparison_out/T5_recal_fold_sensitivity.csv').set_index('wf_id').loc[order]
fig,ax=plt.subplots(figsize=(16.5*CM,12*CM)); plt.subplots_adjust(left=0.22,right=0.99,top=0.96,bottom=0.17)
for yi,w in zip(y,order):
    r=F.loc[w]; c=OK[w.split('_')[0]]
    ax.plot([r.IPA_rc_min,r.IPA_rc_max],[yi,yi],color=c,lw=1); ax.plot(r.IPA_rc_repeated_avg,yi,'o',color=c,ms=3); ax.plot(r.IPA_rc_single,yi,'x',color=c,ms=3)
ax.axvline(0,color='#666666',lw=0.6,ls='--'); ax.set_yticks(y); ax.set_yticklabels([lab(w) for w in order],fontsize=5.4)
ax.set_xlabel('IPA after recalibration across 200 fold assignments (range)')
famlegend(fig,extra=([Line2D([0],[0],marker='o',color='#444444',ls='',ms=4),Line2D([0],[0],marker='x',color='#444444',ls='',ms=4)],['Average of 200 assignments','Single assignment (seed 42)']),ncol=4)
save(fig,'Extra_recalibration_fold_variation')  # not in the paper: values are in Supplementary Table 10B
# S5 PPV and flagged
T7=pd.read_csv(W+'wf_comparison_out/T7_decision_curves.csv'); T7=T7[T7.model!='xgb']
fig,axs=plt.subplots(1,2,figsize=(16.5*CM,7*CM)); plt.subplots_adjust(left=0.08,right=0.99,bottom=0.27,top=0.91,wspace=0.25)
for w,g in T7.groupby('wf_id'):
    g=g.sort_values('threshold'); c=OK[w.split('_')[0]]; lw=1.6 if w=='lasso_basic_3' else 0.5
    axs[0].plot(g.threshold*100,g.PPV_rc*100,color=c,lw=lw,alpha=0.85); axs[1].plot(g.threshold*100,g.flagged_pct_rc,color=c,lw=lw,alpha=0.85)
b=T7[T7.wf_id=='lasso_basic_3'].sort_values('threshold')
axs[0].fill_between(b.threshold*100,b.PPV_rc_lo*100,b.PPV_rc_hi*100,color='#0072B2',alpha=0.15,lw=0)
axs[0].plot([0.5,30],[0.5,30],color='#999999',lw=0.6,ls=':'); axs[0].axhline(15/1448*100,color='#666666',lw=0.6,ls='--')
for ax,(yl,t) in zip(axs,[('Positive predictive value, %','Positive predictive value'),('Patients above threshold, %','Proportion flagged')]):
    ax.set_xscale('log'); ax.set_xlim(0.5,30); ax.set_xticks([0.5,1,2,5,10,30]); ax.set_xticklabels(['0.5','1','2','5','10','30']); ax.set_xlabel('Risk threshold, %'); ax.set_ylabel(yl); ax.set_title(t,fontsize=7)
axs[1].set_yscale('log'); axs[0].set_ylim(0,60)
famlegend(fig)
save(fig,'SupplementaryFig4')
print('ok')
