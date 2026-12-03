"""Figure 2 (revised 2026-12-01) and a supplementary flexible-calibration figure.
A/B: predicted risk by outcome (survivors = density, deaths = individual points),
     before and after out-of-fold logistic recalibration.
C/D: logistic calibration curves with 95% bootstrap bands, before and after recalibration.
Supplementary: loess calibration curves with 95% bootstrap bands.
Inputs: reporting_out/R2_calibration_curves.csv, R3_risk_by_outcome.csv (20261201_reporting_set.R)."""
import os
import numpy as np, pandas as pd, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde
# Working directory: set AOSD_WORKDIR or run from that directory; it must contain reporting_out/
# (from 02_evaluation/20261201_reporting_set.R). Figures are written to <workdir>/figures/.
W = os.path.join(os.environ.get('AOSD_WORKDIR', os.getcwd()), ''); OUT = W + 'figures/'; os.makedirs(OUT, exist_ok=True)
mpl.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 7, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False})
CM = 1 / 2.54
REPS = [('lasso_basic_3', 'Global shift: lasso'), ('glm_basic_3', 'Shift with overfitting: unpenalised LR'),
        ('rf_basic_2', 'Local shift: random forest'), ('svm_basic_1', 'Under-prediction: SVM')]
COL = ['#0072B2', '#000000', '#E69F00', '#CC79A7']
OBS = 15 / 1448
def panel(ax, l, x=-0.16, y=1.03): ax.text(x, y, l, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom')
def save(fig, name): fig.savefig(OUT + name + '.pdf'); fig.savefig(OUT + name + '.png', dpi=600); plt.close(fig)

R = pd.read_csv(W + 'reporting_out/R3_risk_by_outcome.csv')
C = pd.read_csv(W + 'reporting_out/R2_calibration_curves.csv')
TICKS = [-6, -4, -2, 0]; TLAB = ['0.000001', '0.0001', '0.01', '1']

fig = plt.figure(figsize=(16.5 * CM, 13.0 * CM))
gs = fig.add_gridspec(2, 2, left=0.20, right=0.98, top=0.95, bottom=0.14, hspace=0.42, wspace=0.30)
rng = np.random.default_rng(1)
for ai, (col, title) in enumerate([('raw', 'Before recalibration'), ('recal', 'After recalibration')]):
    ax = fig.add_subplot(gs[0, ai]); grid = np.linspace(-7, 0, 400)
    for k, ((w, lab), c) in enumerate(zip(REPS, COL)):
        d = R[R.wf_id == w]; base = len(REPS) - 1 - k
        v0 = np.log10(np.clip(d.loc[d.death == 0, col], 1e-7, 1)); v1 = np.log10(np.clip(d.loc[d.death == 1, col], 1e-7, 1))
        if np.ptp(v0) > 1e-9:
            dens = gaussian_kde(v0, bw_method=0.25)(grid); dens = 0.8 * dens / dens.max()
            ax.fill_between(grid, base, base + dens, color=c, alpha=0.25, lw=0); ax.plot(grid, base + dens, color=c, lw=0.7)
        ax.scatter(v1, base + 0.12 + rng.uniform(-0.06, 0.06, len(v1)), s=7, marker='o', facecolor='white',
                   edgecolor='#222222', lw=0.6, zorder=3)
    ax.axvline(np.log10(OBS), ls='--', lw=0.6, color='#666666')
    ax.set_xlim(-7, 0); ax.set_xticks(TICKS); ax.set_xticklabels(TLAB); ax.set_ylim(-0.1, len(REPS))
    ax.set_yticks([len(REPS) - 1 - k + 0.35 for k in range(len(REPS))])
    ax.set_yticklabels([lab.replace(': ', ':\n') for _, lab in REPS] if ai == 0 else [], fontsize=6)
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel('Predicted risk (log scale)'); ax.set_title(title, fontsize=7); panel(ax, 'AB'[ai], x=-0.05 if ai else -0.42)

for ai, st in enumerate(['raw', 'rc']):
    ax = fig.add_subplot(gs[1, ai])
    for (w, lab), c in zip(REPS, COL):
        g = C[(C.wf_id == w) & (C.state == st) & (C.method == 'logistic')].sort_values('risk')
        g = g[(g.risk >= g.lo_q.iloc[0]) & (g.risk <= g.hi_q.iloc[0])]
        x = np.log10(g.risk)
        ax.fill_between(x, np.log10(np.clip(g.lo, 1e-5, 1)), np.log10(np.clip(g.hi, 1e-5, 1)), color=c, alpha=0.15, lw=0)
        ax.plot(x, np.log10(np.clip(g.est, 1e-5, 1)), color=c, lw=1)
    ax.plot([-4, 0], [-4, 0], color='#999999', lw=0.6)
    ax.set_xlim(-4, 0); ax.set_ylim(-4, 0)
    t = [-4, -3, -2, -1, 0]; tl = ['0.0001', '0.001', '0.01', '0.1', '1']
    ax.set_xticks(t); ax.set_xticklabels(tl); ax.set_yticks(t); ax.set_yticklabels(tl)
    ax.set_xlabel('Predicted risk'); ax.set_ylabel('Observed risk')
    ax.set_title(['Calibration before recalibration', 'Calibration after recalibration'][ai], fontsize=7)
    panel(ax, 'CD'[ai], x=-0.24)
h = [Patch(facecolor=c, alpha=0.5, edgecolor=c) for c in COL] + \
    [Line2D([0], [0], marker='o', ls='', markerfacecolor='white', markeredgecolor='#222222', markersize=4)]
fig.legend(h, [l for _, l in REPS] + ['Death (individual patient)'], loc='lower center', ncol=3, fontsize=6,
           bbox_to_anchor=(0.55, 0.0))
save(fig, 'Figure2')

# ---- Supplementary: flexible (loess) calibration curves with bootstrap bands
fig, axs = plt.subplots(1, 2, figsize=(16.5 * CM, 7.2 * CM)); plt.subplots_adjust(left=0.08, right=0.99, bottom=0.27, top=0.90, wspace=0.28)
for ai, st in enumerate(['raw', 'rc']):
    ax = axs[ai]
    for (w, lab), c in zip(REPS, COL):
        g = C[(C.wf_id == w) & (C.state == st) & (C.method == 'loess')].sort_values('risk')
        g = g[(g.risk >= g.lo_q.iloc[0]) & (g.risk <= g.hi_q.iloc[0])]
        x = np.log10(g.risk)
        ax.fill_between(x, np.clip(g.lo, 0, 1) * 100, np.clip(g.hi, 0, 1) * 100, color=c, alpha=0.15, lw=0)
        ax.plot(x, np.clip(g.est, 0, 1) * 100, color=c, lw=1)
    xs = np.linspace(-4, np.log10(0.5), 50); ax.plot(xs, 10 ** xs * 100, color='#999999', lw=0.6)
    ax.set_xlim(-4, np.log10(0.5)); ax.set_ylim(0, 20)
    ax.set_xticks([-4, -3, -2, -1, np.log10(0.5)]); ax.set_xticklabels(['0.0001', '0.001', '0.01', '0.1', '0.5'])
    ax.set_xlabel('Predicted risk (log scale)'); ax.set_ylabel('Observed risk, %')
    ax.set_title(['Before recalibration', 'After recalibration'][ai], fontsize=7); panel(ax, 'AB'[ai], x=-0.14)
h = [Line2D([0], [0], color=c, lw=1.2) for c in COL]
fig.legend(h, [l for _, l in REPS], loc='lower center', ncol=2, fontsize=6, bbox_to_anchor=(0.5, 0.0))
save(fig, 'SupplementaryFig3')
print('figures written')
