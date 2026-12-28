# -*- coding: utf-8 -*-
"""Threshold / effect-size figure, final_assets palette.

v6 (2026-12-01): panel (d) recomputed on the PRIMARY five FSR levels
(k_rank <= 5) so that it matches the manuscript's group-mean protocol;
v5 (panel d on k_rank <= 3).

v5: panel (d) replaced by the CAC-RBP joint distribution, supervised vs
unsupervised, one point per cell (no averaging), with marginal histograms.
"""
import os
import numpy as np
import pandas as pd
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from matplotlib.legend_handler import HandlerPatch
from scipy.stats import rankdata, gaussian_kde
from sklearn.isotonic import IsotonicRegression

import sys
HERE = os.path.dirname(os.path.abspath(__file__))
EXP = HERE
while not (os.path.isdir(os.path.join(EXP, 'results'))
           and os.path.isdir(os.path.join(EXP, 'fseval'))):
    parent = os.path.dirname(EXP)
    if parent == EXP:
        raise RuntimeError('repository root not found from %s' % HERE)
    EXP = parent
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import style as st                      # noqa: E402
import palette as pal                   # noqa: E402

ROOT = os.path.join(EXP, 'results')
OUT = st.FIGDIR
NULL = 0.139
NL = '%g' % NULL          # repeated tick-label form of the null-band edge ("0.139")
LEVELS = [50, 60, 70, 80, 90]
XS = np.linspace(-0.25, 0.95, 1201)
TASKS = ['classification', 'regression', 'clustering']

st.init()

reg = yaml.safe_load(open(os.path.join(EXP, 'configs', 'datasets.yaml'), encoding='utf-8'))['datasets']
print('registered datasets: %d' % len(reg))

cells = []
for d in reg:
    p = os.path.join(ROOT, d)
    cf = rf = task = None
    for t in TASKS:
        f = os.path.join(p, 'cac_%s.csv' % t)
        if os.path.exists(f):
            cf, task = f, t
        f = os.path.join(p, 'rbp_%s.csv' % t)
        if os.path.exists(f):
            rf = f
    if cf is None or rf is None:
        print('MISSING', d); continue
    C = pd.read_csv(cf, encoding='utf-8-sig').rename(columns={'metric': 'method'})
    R = pd.read_csv(rf, encoding='utf-8-sig')
    M = C[['k', 'method', 'model', 'cac_spearman']].merge(
        R[['k', 'method', 'model', 'rbp', 'acc_raw']], on=['k', 'method', 'model'])
    M['dataset'] = d; M['task'] = task
    cells.append(M)
cells = pd.concat(cells, ignore_index=True)

krank = cells[['dataset', 'k']].drop_duplicates().sort_values(['dataset', 'k']).copy()
krank['k_rank'] = krank.groupby('dataset').cumcount() + 1
cells = cells.merge(krank, on=['dataset', 'k'])

deg = cells.groupby(['dataset', 'task', 'k']).agg(
    pile=('rbp', lambda s: ((s <= 0.5) | (s >= 99.5)).mean()),
    acc_nuniq=('acc_raw', 'nunique')).reset_index()
deg['degenerate'] = (deg.pile > 0.5) | (deg.acc_nuniq <= 2)
cells = cells.merge(deg[['dataset', 'task', 'k', 'degenerate']], on=['dataset', 'task', 'k'])
good = cells[~cells.degenerate].copy()
print('cells total %d, kept %d' % (len(cells), len(good)))

gdf = good.copy()
gdf['k_grp'] = pd.cut(gdf.k_rank, [0, 3, 6, 12],
                      labels=['low FSR', 'mid FSR', 'high FSR'])
GRPS = ['low FSR', 'mid FSR', 'high FSR']
GRANGE = {'low FSR': '10–30%', 'mid FSR': '40–60%', 'high FSR': '70–90%'}
dsc = sorted(gdf.dataset.unique())
print('datasets in groups: %d' % len(dsc))
idmap = {d: i for i, d in enumerate(dsc)}
gdf['dsid'] = gdf.dataset.map(idmap)
IDX = {g: {d: np.where((gdf.k_grp.values == g) & (gdf.dsid.values == idmap[d]))[0]
           for d in dsc} for g in GRPS}

cac = gdf.cac_spearman.values
rbp = gdf.rbp.values


def iso_fit(c, r):
    ir = IsotonicRegression(increasing=True, out_of_bounds='clip')
    ir.fit(c, r)
    return ir.predict(XS)


def cross(curve, lv):
    idx = np.where(curve >= lv)[0]
    return XS[idx[0]] if len(idx) else np.nan


curves = {}
for g in GRPS:
    ii = np.concatenate([IDX[g][d] for d in dsc])
    curves[g] = iso_fit(cac[ii], rbp[ii])

rng = np.random.default_rng(5)
B = 200
boot_curves = {g: [] for g in GRPS}
boot_cross = {g: {lv: [] for lv in LEVELS} for g in GRPS}
for b in range(B):
    pick = rng.choice(dsc, size=len(dsc), replace=True)
    for g in GRPS:
        ii = np.concatenate([IDX[g][d] for d in pick])
        c = iso_fit(cac[ii], rbp[ii])
        boot_curves[g].append(c)
        for lv in LEVELS:
            boot_cross[g][lv].append(cross(c, lv))

rows = []
for g in GRPS:
    for lv in LEVELS:
        arr = np.array(boot_cross[g][lv], float)
        rows.append(dict(k_grp=g, rbp_level=lv, cac_est=cross(curves[g], lv),
                         ci_lo=np.nanpercentile(arr, 2.5), ci_hi=np.nanpercentile(arr, 97.5),
                         reach_pct=100 * np.isfinite(arr).mean()))
cross_tab = pd.DataFrame(rows)
print('\n=== crossings ===')
print(cross_tab.round(3).to_string(index=False))


def band(x):
    if x <= -NULL: return 'A'
    if x < 0: return 'B'
    if x < NULL: return 'C'
    if x < .20: return 'D'
    if x < .30: return 'E'
    if x < .50: return 'F'
    return 'G'


good['band'] = good.cac_spearman.map(band)
print('\nband counts:'); print(good.band.value_counts().sort_index().to_string())

null = good[good.cac_spearman.abs() < NULL].rbp.values
ESB = ['A', 'D', 'E', 'F', 'G']
rows_es = []
for bb in ESB:
    v = good[good.band == bb].rbp.values
    u = rankdata(np.concatenate([v, null]))
    auc = (u[:len(v)].sum() - len(v) * (len(v) + 1) / 2) / (len(v) * len(null))
    rows_es.append(dict(band=bb, n=len(v), auc=auc, med=np.median(v), gt54=100 * (v > 54).mean()))
es = pd.DataFrame(rows_es)
print('\n=== effect size ===')
print(es.round(3).to_string(index=False))

dsets = good.dataset.unique()
OBALL = ['A', 'B', 'C', 'D', 'E', 'F', 'G']
cia = {b: [] for b in ESB}
cim = {b: [] for b in OBALL + ['BC']}   # cluster-bootstrap means, for panel (b) error bars
for _ in range(150):
    pick = rng.choice(dsets, size=len(dsets), replace=True)
    bs = pd.concat([good[good.dataset == s] for s in pick], ignore_index=True)
    for bb in OBALL:
        cim[bb].append(bs[bs.band == bb].rbp.mean())
    cim['BC'].append(bs[bs.band.isin(['B', 'C'])].rbp.mean())
    nr = bs[bs.cac_spearman.abs() < NULL].rbp.values
    for bb in ESB:
        v = bs[bs.band == bb].rbp.values
        u = rankdata(np.concatenate([v, nr]))
        cia[bb].append((u[:len(v)].sum() - len(v) * (len(v) + 1) / 2) / (len(v) * len(nr)))
es['lo'] = [np.nanpercentile(cia[b], 2.5) for b in es.band]
es['hi'] = [np.nanpercentile(cia[b], 97.5) for b in es.band]
print(es.round(3).to_string(index=False))

# ---------- (d) low-k only ----------
rows_pd = []
low = good[good.k_rank <= 3]
for ds, s in low.groupby('dataset'):
    vals = []
    for k, sk in s.groupby('k'):
        if len(sk) < 40:
            continue
        c = sk.cac_spearman.values; r = sk.rbp.values
        ir = IsotonicRegression(increasing=True, out_of_bounds='clip')
        ir.fit(c, r)
        xg = np.linspace(c.min(), c.max(), 400)
        yg = ir.predict(xg)
        idx = np.where(yg >= 70)[0]
        vals.append(xg[idx[0]] if len(idx) else np.nan)
    vals = np.array(vals, float)
    rows_pd.append(dict(dataset=ds, task=s.task.iloc[0], n_k=len(vals),
                        n_reach=int(np.isfinite(vals).sum()),
                        med=np.nanmedian(vals) if np.isfinite(vals).any() else np.nan,
                        q25=np.nanpercentile(vals, 25) if np.isfinite(vals).any() else np.nan,
                        q75=np.nanpercentile(vals, 75) if np.isfinite(vals).any() else np.nan))
port = pd.DataFrame(rows_pd).sort_values('med')
print('\n=== per-dataset crossing for RBP 70 (low FSR only) ===')
print(port.round(3).to_string(index=False))
pf = port.dropna(subset=['med'])
print('\nno low-k coverage: %s' % list(port[port.n_k == 0].dataset))
print('n datasets in panel (d): %d' % len(pf))
print('median %.3f  IQR [%.3f, %.3f]  min %.3f max %.3f' %
      (pf.med.median(), pf.med.quantile(.25), pf.med.quantile(.75), pf.med.min(), pf.med.max()))
print('share within [0.20,0.50]: %.0f%%' % (100 * pf.med.between(.2, .5).mean()))
print('datasets with <2 reachable low-k levels: %s' % list(pf[pf.n_reach < 2].dataset))

# ---------- figure ----------
CACR = pal.ramp_points(st.PAL['cmap_cac'], 256)
def cac_at(q):
    return CACR[int(q * 255)]
GCOL = {'low FSR': st.C_ACC, 'mid FSR': '#35978f', 'high FSR': st.C_CAC}
GLS = {'low FSR': 'solid', 'mid FSR': (0, (5.5, 1.8, 1.6, 1.8)),
       'high FSR': (0, (4.0, 1.6))}
GLW = {'low FSR': 1.0, 'mid FSR': 1.2, 'high FSR': 1.35}
BINC = [cac_at(q) for q in np.linspace(.42, .95, 6)]

fig = st.new_fig(150, width='full')


def plett(ax, ch):
    """Panel letter: top-right, outside the axes, level with the title."""
    ax.annotate(ch, (1.0, 1.0), xycoords='axes fraction', xytext=(0, 3),
                textcoords='offset points', ha='right', va='bottom',
                fontsize=st.FS['panel'], weight='bold', color=st.C_INK, zorder=20)

gs = GridSpec(2, 2, figure=fig, left=0.075, right=0.985, top=0.965, bottom=0.112,
              wspace=0.275, hspace=0.34, width_ratios=[1, 1.145])

ax = fig.add_subplot(gs[0, 0])
ax_a = ax
ax.axhline(50, color=st.C_INK, ls=(0, (1, 2)), lw=.8, alpha=.55, zorder=0)
for g in GRPS:
    lo = np.nanpercentile(np.array(boot_curves[g]), 2.5, axis=0)
    hi = np.nanpercentile(np.array(boot_curves[g]), 97.5, axis=0)
    ax.fill_between(XS, lo, hi, color=GCOL[g], alpha=.12, lw=0, zorder=1)
    ax.plot(XS, curves[g], color=GCOL[g], lw=GLW[g], ls=GLS[g],
            label='%s (%s)' % (g, GRANGE[g]), zorder=2)
for lv in (60, 70, 80, 90):
    ax.axhline(lv, color=st.C_GREY, lw=.5, zorder=3)
ax.axvline(NULL, color=st.C_INK, ls=':', lw=.7, zorder=3)
ax.set_xlim(-0.25, 0.95); ax.set_ylim(28, 100)
ax.set_xlabel('CAC'); ax.set_ylabel('RBP')
ax.set_title('monotone fit by FSR band, 95% cluster bootstrap', pad=3)
ax.legend(frameon=False, loc='lower right', handlelength=1.4, labelspacing=.25)
ax.text(NULL + 0.015, 29.2, NL, fontsize=st.FS['micro'], color=st.C_INK)
st.clean(ax, grid='y'); plett(ax, 'a')
POS_A = ax.get_position()

ax = fig.add_subplot(gs[0, 1])
ax_b = ax
OB = ['A', 'BC', 'D', 'E', 'F', 'G']
LB = ['$\\leq$-%s' % NL, '(-%s,%s)' % (NL, NL), '[%s,0.20)' % NL,
      '[0.20,0.30)', '[0.30,0.50)', '$\\geq$0.50']
SEL = {'A': ['A'], 'BC': ['B', 'C'], 'D': ['D'], 'E': ['E'], 'F': ['F'], 'G': ['G']}
data = [good[good.band.isin(SEL[b])].rbp.values for b in OB]
parts = ax.violinplot(data, showextrema=False, widths=.80)
for i, pc in enumerate(parts['bodies']):
    pc.set_facecolor(BINC[i]); pc.set_alpha(.70); pc.set_edgecolor('none')
med = [np.median(d) for d in data]
mn = [np.mean(d) for d in data]
mlo = [np.nanpercentile(cim[b], 2.5) for b in OB]
mhi = [np.nanpercentile(cim[b], 97.5) for b in OB]
ax.axhline(50, color=st.C_MUTE, ls='--', lw=.6, zorder=1)
ax.set_xticks(range(1, len(OB) + 1))
ax.set_xticklabels(LB, rotation=32, ha='right', fontsize=st.FS['micro'])
ax.set_ylabel('RBP'); ax.set_xlabel('CAC bin')
ax.set_title('RBP distribution within each CAC bin', pad=3)
ax.set_ylim(0, 100)
# median: short tick inside each violin
for i, m in enumerate(med):
    ax.plot([i + 1 - .26, i + 1 + .26], [m, m], color=st.C_ACC, lw=1.2, alpha=.9,
            solid_capstyle='butt', zorder=5, label='median' if i == 0 else None)
# mean: marker + 95% cluster-bootstrap CI, connected
ax.plot(range(1, len(OB) + 1), mn, color=st.C_ACC, lw=.8, alpha=.9, zorder=3)
ax.errorbar(range(1, len(OB) + 1), mn,
            yerr=[np.array(mn) - np.array(mlo), np.array(mhi) - np.array(mn)],
            fmt='o', ms=3.2, mfc=st.C_ACC, mec='white', mew=.6, color=st.C_ACC,
            ecolor=st.C_ACC, elinewidth=.8, capsize=2.2, capthick=.8, zorder=4,
            label='mean, 95% CI')
# numeric labels: clear of the CI caps and of the median tick
DY = [3, 6, 6, 8, 8, None]
BB = dict(fc=st.C_BG, ec='none', alpha=.92, pad=.5)
for i, m in enumerate(mn):
    if DY[i] is None:                      # last bin: sit above the median tick
        ax.annotate('%.0f' % m, (i + 1, med[i]), textcoords='offset points',
                    xytext=(0, 4), ha='center', va='bottom',
                    fontsize=st.FS['micro'], color=st.C_ACC, zorder=7, bbox=BB)
    else:
        ax.annotate('%.0f' % m, (i + 1, mhi[i]), textcoords='offset points',
                    xytext=(0, DY[i]), ha='center', va='bottom',
                    fontsize=st.FS['micro'], color=st.C_ACC, zorder=7, bbox=BB)
ax.legend(frameon=True, framealpha=1, edgecolor='none', facecolor='white',
          fontsize=st.FS['micro'], loc='lower right', handlelength=1.2,
          labelspacing=.2, borderpad=.25, handletextpad=.4)
p = ax.get_position()
print('pos a', np.round(POS_A.bounds, 4), 'pos b', np.round(p.bounds, 4))
ax.set_position([p.x0, POS_A.y0, p.width, POS_A.height])
st.clean(ax, grid='y'); plett(ax, 'b')

ax = fig.add_subplot(gs[1, 0])
ax_c = ax
x = np.arange(len(ESB))
# right-half violins: bootstrap distribution of the AUC itself
# violins: bootstrap distribution of the AUC itself, mirroring panel (b)
hv = ax.violinplot([np.array(cia[b], float) for b in ESB], positions=x,
                   widths=.55, showextrema=False)
for pc in hv['bodies']:
    pc.set_facecolor(st.C_CAC); pc.set_alpha(.24)
    pc.set_edgecolor(st.C_CAC); pc.set_linewidth(.4); pc.set_zorder(1)
ax.errorbar(x[1:], es.auc[1:], yerr=[es.auc[1:] - es.lo[1:], es.hi[1:] - es.auc[1:]],
            fmt='none', ecolor=st.C_GREY, elinewidth=.7, capsize=1.8, capthick=.7, zorder=2)
ax.errorbar(x[:1], es.auc[:1], yerr=[es.auc[:1] - es.lo[:1], es.hi[:1] - es.auc[:1]],
            fmt='none', ecolor=st.C_GREY, elinewidth=.7, capsize=1.8, capthick=.7, zorder=2)
ax.plot(x, es.auc, '-', color=st.C_CAC, lw=.9, zorder=2)
ax.plot(x[1:], es.auc[1:], 'o', color=st.C_CAC, ms=3.4, zorder=3)
ax.plot(x[:1], es.auc[:1], 'o', color=st.C_ACC, ms=3.4, zorder=3)
ax.axhline(0.5, color=st.C_MUTE, ls='--', lw=.6, zorder=1)
ax.set_xticks(list(x[:1]) + [0.5] + list(x[1:]))
LBc = ['$\\leq$-%s' % NL, 'null', '[%s,0.20)' % NL, '[0.20,0.30)',
       '[0.30,0.50)', '$\\geq$0.50']
ax.set_xticklabels(LBc, rotation=32, ha='right', fontsize=st.FS['micro'])
for tl_ in ax.get_xticklabels():
    if tl_.get_text() == 'null':
        tl_.set_color(st.C_MUTE); tl_.set_fontstyle('italic')
ax.axvline(0.5, color=st.C_GREY, ls=(0, (1, 2)), lw=.5, alpha=.9, zorder=1)
ax.set_ylim(0.30, 0.92); ax.set_xlim(-0.4, len(ESB) - 0.6)
ax.set_ylabel('P[bin $>$ null band]'); ax.set_xlabel('CAC bin', labelpad=10)
ax.set_title('advantage over the no-signal band, 95% CI', pad=3)
for i in range(len(ESB)):
    ax.annotate('%.2f' % es.auc.iloc[i], (x[i], max(es.auc.iloc[i], es.hi.iloc[i])),
                textcoords='offset points', xytext=(0, 4), ha='center', va='bottom',
                fontsize=st.FS['micro'])
ax.annotate('null = 0.5', (len(ESB) - 0.62, 0.5), ha='right', va='bottom',
            fontsize=st.FS['micro'], color=st.C_MUTE)
st.clean(ax, grid='y'); plett(ax, 'c')

# (d) uses a nested gridspec created below; no placeholder axes here
pp = pf.reset_index(drop=True)
xx = np.arange(1, len(pp) + 1)
tc = st.TASK_COLS

# joint distribution, one point per cell, low-k levels only, coloured by family
D = good[good.task.isin(['classification', 'regression']) & (good.k_rank <= 5)].copy()
D['method'] = D['method'].map(st.canon)   # results/ still stores the legacy key 'MRMR'
D['kind'] = ['super' if m in st.sup_set(t) else 'unsup'
             for t, m in zip(D.task, D.method)]
print('\n=== super vs unsup (primary five levels) ===')
for kd, g in D.groupby('kind'):
    print('  %-5s n=%5d CAC med %.3f q10 %.3f q90 %.3f | |CAC|<0.139 %.1f%% | '
          'RBP med %.1f q10 %.1f q90 %.1f | RBP>70 %.1f%%' % (
              kd, len(g), g.cac_spearman.median(), g.cac_spearman.quantile(.1),
              g.cac_spearman.quantile(.9), 100 * (g.cac_spearman.abs() < NULL).mean(),
              g.rbp.median(), g.rbp.quantile(.1), g.rbp.quantile(.9),
              100 * (g.rbp > 70).mean()))

gsd = gs[1, 1].subgridspec(2, 2, width_ratios=[1, .13], height_ratios=[.19, 1],
                           wspace=.02, hspace=.02)
GXc = np.linspace(-0.25, 0.95, 220)
GYc = np.linspace(0, 100, 160)

axm = fig.add_subplot(gsd[0, 0])
BC = np.arange(-0.25, 1.0001, 0.028)
for kd, cc in (('super', st.C_SUPER), ('unsup', st.C_UNSUP)):
    axm.hist(D[D.kind == kd].cac_spearman.values, bins=BC, density=True,
             histtype='bar', rwidth=.86, color=cc, alpha=.55, edgecolor='none', lw=0)
axm.set_xlim(-0.25, 0.95)
axm.set_xticks([]); axm.set_yticks([])
for s in ('top', 'right', 'bottom'):
    axm.spines[s].set_visible(False)
axm.tick_params(bottom=False)

ax = fig.add_subplot(gsd[1, 0])
ax.axvspan(-NULL, NULL, color=st.C_GREY, alpha=.22, lw=0, zorder=0)
ax.axhline(50, color=st.C_MUTE, ls=(0, (1, 2)), lw=.7, zorder=0)
for kd, cc, lab in (('super', st.C_SUPER, 'supervised'),
                    ('unsup', st.C_UNSUP, 'unsupervised')):
    g = D[D.kind == kd]
    ax.plot(g.cac_spearman, g.rbp, 'o', ms=1.8, color=cc, alpha=.30,
            mec='none', rasterized=True, zorder=2)
    kde = gaussian_kde(np.vstack([g.cac_spearman.values, g.rbp.values]))
    gx, gy = np.meshgrid(GXc[::2], GYc[::2])
    zz = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    zz /= zz.max()
    cs = ax.contour(gx, gy, zz, levels=[.25, .6, .9], colors=[cc],
                    linewidths=[.5, .7, 1.0], alpha=.85, zorder=3)
    mx, my = np.median(g.cac_spearman), np.median(g.rbp)
    ax.plot([mx], [my], marker='D', ms=3.0, color=cc, mec='white', mew=.5, zorder=5)
    TGT = {.25: (0.52, 0.10), .6: (0.26, 0.02), .9: (0.74, 0.20)}
    for li, lev in enumerate([.25, .6, .9]):
        segs = cs.allsegs[li]
        if not segs:
            continue
        p = np.asarray(max(segs, key=len))
        ok = (p[:, 1] >= 6) & (p[:, 1] <= 93) & (p[:, 0] <= 0.70)
        if not ok.any():
            ok = (p[:, 1] >= 3) & (p[:, 1] <= 96)
        q = p[ok] if ok.any() else p
        tgt = TGT[lev][0] if kd == 'super' else TGT[lev][1]
        j = int(np.argmin(np.abs(q[:, 0] - tgt)))
        vx, vy = q[j]
        ax.annotate('%d%%' % round(lev * 100), (vx, vy), textcoords='offset points',
                    xytext=(0, 4), ha='center', va='bottom', color=cc, zorder=6,
                    fontsize=st.FS['micro'],
                    bbox=dict(fc=st.C_BG, ec='none', alpha=.78, pad=.8))
ax.set_xlim(-0.25, 0.95); ax.set_ylim(0, 100)
ax.set_xticks([-0.2, 0, 0.2, 0.4, 0.6, 0.8])
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.set_xlabel('CAC'); ax.set_ylabel('RBP')
st.clean(ax)
plett(axm, 'd')
ax.annotate('FSR $\\leq$ 50% only', (0.985, 0.03), xycoords='axes fraction',
            ha='right', va='bottom', fontsize=st.FS['micro'], color=st.C_MUTE)

axs = fig.add_subplot(gsd[1, 1], sharey=ax)
axs.autoscale(enable=False)
BR = np.arange(0, 101, 5)
for kd, cc in (('super', st.C_SUPER), ('unsup', st.C_UNSUP)):
    axs.hist(D[D.kind == kd].rbp.values, bins=BR, density=True, orientation='horizontal',
             histtype='stepfilled', color=cc, alpha=.45, lw=0)
axs.set_ylim(0, 100); ax.set_ylim(0, 100)
axs.set_xticks([]); axs.tick_params(left=False, labelleft=False, right=False)
for s in ('top', 'right', 'bottom'):
    axs.spines[s].set_visible(False)
axs.tick_params(left=False)

# Match all four plotting axes (a, b, c, d main scatter) to one common width.
POS_D = ax.get_position()
POS_C = ax_c.get_position()
ax_a.set_position([POS_A.x0, POS_A.y0, POS_D.width, POS_A.height])
ax_b.set_position([POS_D.x0, POS_A.y0, POS_D.width, POS_A.height])
ax_c.set_position([POS_C.x0, POS_C.y0, POS_D.width, POS_C.height])
print('pos a final', np.round(ax_a.get_position().bounds, 4),
      'pos b final', np.round(ax_b.get_position().bounds, 4),
      'pos c final', np.round(ax_c.get_position().bounds, 4),
      'pos d', np.round(POS_D.bounds, 4))

hd = [ax.scatter([], [], s=11, color=cc, edgecolors='none', label=lb)
      for lb, cc in (('supervised', st.C_SUPER), ('unsupervised', st.C_UNSUP))]
hd.append(Line2D([], [], marker='D', ms=3.0, ls='none', color=st.C_INK,
                 mec='white', mew=.5, label='group median'))


def _ring(legend, orig_handle, xdescent, ydescent, width, height, fontsize):
    return Ellipse((width / 2. - xdescent, height / 2. - ydescent), width, height * .55,
                   fill=False, edgecolor=orig_handle.get_edgecolor(), lw=.9)


RING = Ellipse((0, 0), 1, .55, fill=False, edgecolor=st.C_INK, lw=.9,
               label='density rings')
ax.legend(handles=hd + [RING], loc='lower left', bbox_to_anchor=(0.0, 1.0),
          bbox_transform=axm.transAxes, ncol=2, frameon=False, handletextpad=.25,
          handlelength=1.6, columnspacing=1.0, labelspacing=.22, fontsize=st.FS['micro'],
          borderaxespad=.1, handler_map={Ellipse: HandlerPatch(patch_func=_ring)})
D[['dataset', 'task', 'k', 'method', 'model', 'cac_spearman', 'rbp', 'kind']].to_csv(
    os.path.join(EXP, 'results', 'fig8d_cells_primary5.csv'), index=False, encoding='utf-8-sig')

out_png = os.path.join(OUT, 'main-fig6.png')
out_svg = os.path.join(OUT, 'main-fig6.svg')
fig.savefig(out_png, dpi=st.DPI, facecolor=st.C_BG)
fig.savefig(out_svg, facecolor=st.C_BG)
plt.close(fig)

cross_tab.round(3).to_csv(os.path.join(st.DATADIR, 'main_fig6_cross_tab.csv'), index=False, encoding='utf-8-sig')
es.round(3).to_csv(os.path.join(st.DATADIR, 'main_fig6_effect_size.csv'), index=False, encoding='utf-8-sig')
port.round(3).to_csv(os.path.join(st.DATADIR, 'main_fig6_portfolio.csv'), index=False, encoding='utf-8-sig')
print('\nsaved')


