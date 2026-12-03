import numpy as np, pandas as pd, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.model_selection import StratifiedKFold
from scipy.special import logit, expit
from scipy.stats import gaussian_kde
import statsmodels.api as sm
import os
# Working directory holding the inputs (all_test_pred.csv, wf_comparison_out/, coef_review_out/);
# set AOSD_WORKDIR or run from that directory. Figures are written to <workdir>/figures/.
W=os.path.join(os.environ.get('AOSD_WORKDIR', os.getcwd()), ''); OUT=W+'figures/'; os.makedirs(OUT, exist_ok=True)
mpl.rcParams.update({'font.family':'Liberation Sans','font.size':7,'axes.linewidth':0.6,'xtick.major.width':0.5,'ytick.major.width':0.5,
 'xtick.major.size':2.5,'ytick.major.size':2.5,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False})
CM=1/2.54
OK={'glm':'#000000','lasso':'#0072B2','glmnet':'#56B4E9','ridge':'#009E73','rf':'#E69F00','svm':'#CC79A7'}
FAM={'glm':'Unpenalised LR','lasso':'Lasso','glmnet':'Elastic net','ridge':'Ridge','rf':'Random forest','svm':'SVM'}
def panel(ax,l,x=-0.16,y=1.04): ax.text(x,y,l,transform=ax.transAxes,fontsize=9,fontweight='bold',va='bottom',ha='left')
def save(fig,name):
    fig.savefig(OUT+name+'.pdf'); fig.savefig(OUT+name+'.png',dpi=600); plt.close(fig)

# ---------------- Figure 1
def box(ax,x,y,w,h,txt,fc='#FFFFFF',ec='#333333',fs=6.5,bold=False,ha='center'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.004,rounding_size=0.01',fc=fc,ec=ec,lw=0.6))
    ax.text(x+(w/2 if ha=='center' else 0.012),y+h/2,txt,ha=ha,va='center',fontsize=fs,fontweight='bold' if bold else 'normal',linespacing=1.25)
def arrow(ax,x1,y1,x2,y2): ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='-|>',lw=0.6,color='#333333',mutation_scale=6))
fig=plt.figure(figsize=(16.5*CM,12.5*CM))
axA=fig.add_axes([0.0,0.0,0.43,0.95]); axB=fig.add_axes([0.45,0.0,0.55,0.95])
for a in (axA,axB): a.set_xlim(0,1); a.set_ylim(0,1); a.axis('off')
axA.text(0.0,1.01,'A',fontsize=9,fontweight='bold',transform=axA.transAxes); axB.text(0.0,1.01,'B',fontsize=9,fontweight='bold',transform=axB.transAxes)
# A flow
bx,bw=0.03,0.55
box(axA,bx,0.88,bw,0.09,'Patients with an adult-onset Still\'s\ndisease code, NHIS 2002–2022\nn = 15,000')
box(axA,bx,0.70,bw,0.07,'Met inclusion criteria\nn = 5,895')
box(axA,bx,0.53,bw,0.07,'Age and sex recorded\nn = 5,879')
box(axA,bx,0.33,bw,0.09,'Study cohort  n = 4,825\nDeaths within 1 year: 51 (1.06%)',fc='#EAF2F8',bold=True)
sx,sw=0.62,0.375
box(axA,sx,0.775,sw,0.09,'Excluded n = 9,105\nFirst code outside a general or\ntertiary hospital, < 3 visits and\nno admission, or no high-dose\nglucocorticoid',fs=5.3,ha='left')
box(axA,sx,0.605,sw,0.05,'Excluded n = 16\nMissing age or sex',fs=5.3,ha='left')
box(axA,sx,0.425,sw,0.09,'Excluded n = 1,054\nOther autoimmune disease or\nmalignancy within ±3 months,\nor age < 15 years',fs=5.3,ha='left')
cx=bx+bw/2
arrow(axA,cx,0.88,cx,0.77); arrow(axA,cx,0.70,cx,0.60); arrow(axA,cx,0.53,cx,0.42)
for yy in (0.825,0.65,0.47): axA.plot([cx,sx],[yy,yy],lw=0.6,color='#333333'); arrow(axA,sx-0.03,yy,sx,yy)
box(axA,0.03,0.08,0.44,0.12,'Development set (70%)\nn = 3,377\ndeaths 36 (1.07%)\ntuning and fitting',fs=6)
box(axA,0.53,0.08,0.44,0.12,'Validation set (30%)\nn = 1,448\ndeaths 15 (1.04%)\nall performance estimates',fs=6)
arrow(axA,cx,0.33,0.25,0.20); arrow(axA,cx,0.33,0.75,0.20)
axA.text(0.64,0.27,'Random split,\nstratified by outcome',ha='left',va='center',fontsize=5.6,style='italic',linespacing=1.15)
# B pipeline
y=0.865
box(axB,0.02,y,0.96,0.115,'35 candidate predictors: claims up to 3 months after the index date\nand the nearest health screening (body mass index, smoking)\nDemographics · comorbidity · healthcare use · medication coverage ·\ncluster label (inputs include information after the prediction time)',fs=5.6)
box(axB,0.02,0.72,0.46,0.12,'6 preprocessing recipes\n3 medication windows (1 mo, 3 mo, both)\n× 2 scales (original, transformed)\nImputation · dummy coding · SMOTE 1:2 ·\nstandardisation (within resamples)',fs=5.6)
box(axB,0.52,0.72,0.46,0.12,'7 algorithms\nUnpenalised LR · lasso · ridge ·\nelastic net · random forest ·\nXGBoost · SVM (radial)',fs=5.6)
box(axB,0.02,0.56,0.96,0.10,'42 workflows (6 × 7) tuned by grid search, 5-fold cross-validation × 5 repeats,\nrefitted on the development set and applied once to the validation set',fs=6,fc='#F4F4F4')
arrow(axB,0.5,0.865,0.25,0.84); arrow(axB,0.5,0.865,0.75,0.84); arrow(axB,0.25,0.72,0.35,0.66); arrow(axB,0.75,0.72,0.65,0.66)
box(axB,0.55,0.42,0.43,0.09,'XGBoost (6 workflows) excluded:\nhyperparameter ranges on the wrong\nscale (Supplementary Table 6)',fs=5.6,fc='#FDEDEC',ec='#A93226')
box(axB,0.02,0.42,0.48,0.09,'36 workflows compared\n(6 algorithms × 6 recipes)',fc='#EAF2F8',bold=True)
arrow(axB,0.26,0.56,0.26,0.51); arrow(axB,0.70,0.56,0.76,0.51)
evals=[('Discrimination','ROC-AUC\naverage precision'),('Calibration and\naccuracy','CITL vs expected −3.84\nslope · Brier · IPA'),('Recalibration','out-of-fold logistic\n200 fold assignments'),('Net benefit','decision curves\n0.5–30% · PPV')]
for i,(h,t) in enumerate(evals):
    x0=0.02+i*0.245
    box(axB,x0,0.18,0.225,0.16,'',fs=5.6)
    axB.text(x0+0.1125,0.30,h,ha='center',va='center',fontsize=6,fontweight='bold',linespacing=1.1)
    axB.text(x0+0.1125,0.225,t,ha='center',va='center',fontsize=5.1,linespacing=1.2)
axB.plot([0.26,0.26],[0.42,0.38],lw=0.6,color='#333333')
axB.plot([0.13,0.87],[0.38,0.38],lw=0.6,color='#333333')
for i in range(4):
    xc=0.02+i*0.245+0.1125; arrow(axB,xc,0.38,xc,0.34)
box(axB,0.02,0.03,0.96,0.10,'Uncertainty: 2,000 paired, outcome-stratified bootstrap replicates,\nrecalibration re-estimated in each; comparison with the best workflow\nfor each measure; no final model selected',fs=5.6,fc='#F4F4F4')
arrow(axB,0.5,0.18,0.5,0.13)
save(fig,'Figure1')

# ---------------- Figure 2 (superseded: the article's Fig. 2 is drawn by make_figure2_v2.py, run afterwards;
# this block is kept because it also imports Line2D used by Figure 3)
P=pd.read_csv(W+'all_test_pred.csv',encoding='utf-8-sig')
reps=[('lasso_basic_3','Global shift: lasso'),('glm_basic_3','Shift with overfitting: unpenalised LR'),('rf_basic_2','Local shift: random forest'),('svm_basic_1','Under-prediction: SVM')]
cols=['#0072B2','#000000','#E69F00','#CC79A7']
def recal(p,y,nrep=200):
    lp=logit(np.clip(p,1e-9,1-1e-9)); acc=np.zeros_like(p)
    for k in range(nrep):
        skf=StratifiedKFold(10,shuffle=True,random_state=k); out=np.zeros_like(p)
        for tr,te in skf.split(lp,y):
            m=sm.GLM(y[tr],sm.add_constant(lp[tr]),family=sm.families.Binomial()).fit()
            out[te]=m.predict(sm.add_constant(lp[te],has_constant='add'))
        acc+=out
    return np.clip(acc/nrep,1e-9,1-1e-9)
D={}
for w,_ in reps:
    d=P[P.wf_id==w].sort_values('row_test'); p=d['.pred_1'].values.astype(float); y=d['ev.ou2'].values.astype(int)
    p=np.clip(p,1e-9,1-1e-9); D[w]=(p,recal(p,y),y)
fig,axs=plt.subplots(1,3,figsize=(16.5*CM,6.2*CM)); plt.subplots_adjust(left=0.07,right=0.99,bottom=0.30,top=0.90,wspace=0.38)
grid=np.linspace(-7,0,400)
obs=15/1448
for ai,(key,title) in enumerate([(0,'Before recalibration'),(1,'After recalibration')]):
    ax=axs[ai]
    for (w,lab),c in zip(reps,cols):
        v=np.log10(np.clip(D[w][key],1e-7,1)); kd=gaussian_kde(v,bw_method=0.25); dens=kd(grid)
        ax.plot(grid,dens/dens.max(),color=c,lw=1)
    ax.axvline(np.log10(obs),ls='--',lw=0.6,color='#666666')
    ax.set_xlim(-7,0); ax.set_xticks([-6,-4,-2,0]); ax.set_xticklabels([r'$10^{-6}$',r'$10^{-4}$','0.01','1'])
    ax.set_xlabel('Predicted risk (log scale)'); ax.set_ylabel('Relative density'); ax.set_title(title,fontsize=7); ax.set_ylim(0,1.08)
    panel(ax,'AB'[ai],x=-0.2)
ax=axs[2]
lo=np.linspace(np.log10(1e-4),0,200)
for (w,lab),c in zip(reps,cols):
    p,pr,y=D[w]
    for arr,ls in [(p,'-'),(pr,'--')]:
        lp=logit(arr); m=sm.GLM(y,sm.add_constant(lp),family=sm.families.Binomial()).fit()
        q=np.quantile(arr,[0.025,0.975]); xs=np.linspace(np.log10(q[0]),np.log10(q[1]),100)
        ys=expit(m.params[0]+m.params[1]*logit(10**xs)); ax.plot(xs,np.log10(ys),color=c,ls=ls,lw=1)
ax.plot([-4,0],[-4,0],color='#999999',lw=0.6)
ax.set_xlim(-4,0); ax.set_ylim(-4,0); ax.set_xticks([-4,-3,-2,-1,0]); ax.set_xticklabels(['0.0001','0.001','0.01','0.1','1']); ax.set_yticks([-4,-3,-2,-1,0]); ax.set_yticklabels(['0.0001','0.001','0.01','0.1','1'])
ax.set_xlabel('Predicted risk'); ax.set_ylabel('Observed risk'); ax.set_title('Calibration curves',fontsize=7); panel(ax,'C',x=-0.24)
from matplotlib.lines import Line2D
h=[Line2D([0],[0],color=c,lw=1.2) for c in cols]+[Line2D([0],[0],color='#444444',ls='-',lw=1),Line2D([0],[0],color='#444444',ls='--',lw=1)]
fig.legend(h,[l for _,l in reps]+['Before recalibration','After recalibration'],loc='lower center',ncol=3,fontsize=6,bbox_to_anchor=(0.5,0.0))
save(fig,'Figure2')

# ---------------- Figure 3
T=pd.read_csv(W+'wf_comparison_out/T7_decision_curves.csv'); T=T[T.model!='xgb']
fig,axs=plt.subplots(1,2,figsize=(16.5*CM,7.0*CM)); plt.subplots_adjust(left=0.08,right=0.99,bottom=0.27,top=0.91,wspace=0.25)
ta=T[T.wf_id=='lasso_basic_3'].sort_values('threshold')
for ai,col in enumerate(['NB_raw','NB_rc']):
    ax=axs[ai]
    for w,g in T.groupby('wf_id'):
        g=g.sort_values('threshold'); fam=w.split('_')[0]
        if ai==1 and w=='lasso_basic_3': continue
        ax.plot(g.threshold*100,g[col],color=OK[fam],lw=0.5,alpha=0.75)
    if ai==1:
        ax.fill_between(ta.threshold*100,ta.NB_rc_lo,ta.NB_rc_hi,color='#0072B2',alpha=0.18,lw=0)
        ax.plot(ta.threshold*100,ta.NB_rc,color='#0072B2',lw=1.6)
    ax.plot(ta.threshold*100,ta.NB_treat_all,color='#444444',ls='--',lw=0.9)
    ax.axhline(0,color='#AAAAAA',lw=1.0,zorder=0)
    ax.set_xscale('log'); ax.set_xlim(0.5,30); ax.set_xticks([0.5,1,2,5,10,30]); ax.set_xticklabels(['0.5','1','2','5','10','30'])
    ax.set_ylim(-12,9); ax.set_xlabel('Risk threshold, %'); ax.set_ylabel('Net benefit per 1,000 patients')
    ax.set_title(['Uncalibrated predictions','Recalibrated predictions'][ai],fontsize=7); panel(ax,'AB'[ai],x=-0.13)
h=[Line2D([0],[0],color=OK[k],lw=1) for k in OK]+[Line2D([0],[0],color='#0072B2',lw=1.8),Line2D([0],[0],color='#444444',ls='--',lw=0.9),Line2D([0],[0],color='#AAAAAA',lw=1.0)]
fig.legend(h,[FAM[k] for k in OK]+['Lasso, 3 mo, original (95% CI band)','Treat all','Treat none'],loc='lower center',ncol=5,fontsize=6,bbox_to_anchor=(0.5,0.0))
save(fig,'Figure3')

# ---------------- Figure 4
C1=pd.read_csv(W+'coef_review_out/C1_coef_matrix.csv').set_index('term')
C2=pd.read_csv(W+'coef_review_out/C2_coef_consistency.csv')
order=C2.term.tolist(); core=set(C2[C2.core].term)
cols=['ridge_basic_1','ridge_basic_2','ridge_trans_1','ridge_trans_2','glmnet_basic_1','lasso_basic_1','glmnet_trans_3']
clab=['Ridge\n1+3 mo\nO','Ridge\n1 mo\nO','Ridge\n1+3 mo\nT','Ridge\n1 mo\nT','Elastic net\n1+3 mo\nO','Lasso\n1+3 mo\nO','Elastic net†\n3 mo\nT']
M=C1.loc[order,cols].values; G=C1.loc[order,'glm_basic_1'].values
LABMAP={'Glucocorticoid, 1 mo':'Glucocorticoids, 1 mo','Glucocorticoid, 3 mo':'Glucocorticoids, 3 mo','csDMARD, 1 mo':'csDMARDs, 1 mo','csDMARD, 3 mo':'csDMARDs, 3 mo',
 'bDMARD, 1 mo':'bDMARDs, 1 mo','bDMARD, 3 mo':'bDMARDs, 3 mo','NSAID, 1 mo':'NSAIDs, 1 mo','NSAID, 3 mo':'NSAIDs, 3 mo',
 'Immunosuppressant, 1 mo':'Other immunosuppressants, 1 mo','Immunosuppressant, 3 mo':'Other immunosuppressants, 3 mo','CCI score':'Modified CCI score',
 'Peptic ulcer':'Peptic ulcer disease','Hemi-/paraplegia':'Hemiplegia/paraplegia','Inpatient admissions, 1st month':'Admissions, 1 mo',
 'Outpatient visits, 1st month':'Outpatient visits, 1 mo','Disability':'Registered disability'}  # row labels as in Table 1
labels=[LABMAP.get(l,l) for l in C2.label]
fig=plt.figure(figsize=(16.5*CM,15.5*CM))
ax=fig.add_axes([0.27,0.07,0.56,0.84]); axg=fig.add_axes([0.845,0.07,0.06,0.84])
from matplotlib.colors import TwoSlopeNorm
vmax=0.3; cmap=plt.get_cmap('RdBu_r')
n=len(order)
for i in range(n):
    for j in range(len(cols)):
        v=M[i,j]
        if np.isnan(v): fc='#D9D9D9'; txt='n/a'; tc='#777777'
        elif v==0: fc='#FFFFFF'; txt='0'; tc='#AAAAAA'
        else:
            fc=cmap(0.5+0.5*np.clip(v/vmax,-1,1)); txt=f'{v:.2f}'.replace('-','−'); tc='white' if abs(v)>0.22 else 'black'
        ax.add_patch(plt.Rectangle((j,n-1-i),1,1,fc=fc,ec='#FFFFFF',lw=0.5))
        ax.text(j+0.5,n-1-i+0.5,txt,ha='center',va='center',fontsize=4.6,color=tc)
    g=G[i]
    axg.add_patch(plt.Rectangle((0,n-1-i),1,1,fc='#F2F2F2',ec='#FFFFFF',lw=0.5))
    axg.text(0.5,n-1-i+0.5,'' if np.isnan(g) else f'{g:.2f}'.replace('-','−'),ha='center',va='center',fontsize=4.6,color='#555555')
for a,k in [(ax,len(cols)),(axg,1)]:
    a.set_xlim(0,k); a.set_ylim(0,n); a.set_yticks([]); a.tick_params(length=0)
    for s in a.spines.values(): s.set_visible(False)
ax.set_yticks(np.arange(n)+0.5); ax.set_yticklabels(labels[::-1],fontsize=5.6)
for t,term in zip(ax.get_yticklabels(),order[::-1]):
    if term in core: t.set_fontweight('bold')
ax.xaxis.tick_top(); ax.set_xticks(np.arange(len(cols))+0.5); ax.set_xticklabels(clab,fontsize=5.4)
axg.xaxis.tick_top(); axg.set_xticks([0.5]); axg.set_xticklabels(['Unpenalised\nLR (ref.)\n1+3 mo O'],fontsize=5.4,color='#555555')
cax=fig.add_axes([0.40,0.030,0.30,0.009])
sm_=mpl.cm.ScalarMappable(cmap=cmap,norm=mpl.colors.Normalize(-vmax,vmax)); cb=fig.colorbar(sm_,cax=cax,orientation='horizontal')
cb.set_label('Standardised coefficient (log-odds of death); colour saturates at ±0.30',fontsize=5.6); cb.ax.xaxis.set_label_position('top'); cb.ax.tick_params(labelsize=5.4)
save(fig,'Figure4')
print('done')
