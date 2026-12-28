"""Revision 2 analyses on the finished runs (no GPU needed):
 1. convergence of the 50 CV runs (best epoch, epochs run, early stopping)
 2. phase-specific results on the lockbox test set (ensemble), with paired tests between models per phase
 3. failure analysis on the lockbox test set by lesion size, morphology, subtype and phase
    (empty predictions, Dice < 0.2, mean Dice), for the ablation models and the main encoders
Lesion size is in pixels of the 256 x 256 slice here; out/eval3d gives the voxel spacing to convert to mm.
Usage: python test_analysis.py  -> prints and writes out/conv_*.csv, out/phase_*.csv, out/fail_*.csv"""
from paths import CODE, SPLIT, ROOT, RUNS, NPY, OUT
import glob, json, os
import numpy as np, pandas as pd
from scipy.ndimage import label
from scipy.stats import wilcoxon, friedmanchisquare
R2 = ROOT
MASKS = NPY / 'masks'
sp = pd.read_csv(SPLIT).set_index('patient_id').tumor_type
ABL = ['r50', 'r50_se', 'r50_cbam', 'r50_aspp', 'r50_cbam_aspp']
ENC = ['r50', 'effb3', 'swin_t', 'mambavision_t', 'r50_unet', 'vanilla_unet']
pd.set_option('display.width', 250)

def holm(p):
    p = pd.Series(p, dtype=float); o = p.sort_values()
    adj = np.maximum.accumulate([(len(p) - i) * v for i, v in enumerate(o)]).clip(max=1)
    return pd.Series(adj, index=o.index)[p.index]

# 1. convergence
rows = []
for f in sorted(glob.glob(os.path.join(RUNS, '[!_]*', 'f[0-4]', 'summary.json'))):
    s = json.load(open(f)); h = pd.read_csv(os.path.join(os.path.dirname(f), 'history.csv'))
    rows.append(dict(run=f.split(os.sep)[-3], fold=int(f.split(os.sep)[-2][1]), status=s['status'], epochs_run=s['epochs_run'],
                     best_epoch=s['best_epoch'] + 1, best_val=h.val_patient_dice.max(),
                     last3_minus_best=h.val_patient_dice.tail(3).mean() - h.val_patient_dice.max()))
C = pd.DataFrame(rows)
cs = C.groupby('run').agg(early_stopped=('status', lambda x: f"{(x == 'early_stopping').sum()}/{len(x)}"),
                          epochs_run=('epochs_run', 'mean'), best_epoch_median=('best_epoch', 'median'),
                          best_epoch_range=('best_epoch', lambda x: f'{x.min()}-{x.max()}'), last3_minus_best=('last3_minus_best', 'mean'))
print('1. CONVERGENCE (epoch = 8,000 slices; max 24, patience 6)\n', cs.round(3).to_string(), '\n')
C.to_csv(os.path.join(OUT, 'conv_runs.csv'), index=False); cs.to_csv(os.path.join(OUT, 'conv_summary.csv'))

# load test results (ensemble)
D = {m: pd.read_csv(os.path.join(R2, 'test', m, 'test_results_ensemble.csv')) for m in sorted(os.listdir(os.path.join(R2, 'test')))
     if os.path.exists(os.path.join(R2, 'test', m, 'test_results_ensemble.csv'))}
base = D['r50'][['file', 'patient_id', 'phase', 'gt_px']].copy()
for m, d in D.items():
    assert (d.file.values == base.file.values).all(), m

# 2. phase
PP = {m: d.groupby(['patient_id', 'phase']).Dice.mean() for m, d in D.items()}
PP = pd.DataFrame(PP)
ph = PP.groupby(level='phase').mean().T
order = ph.mean(1).sort_values(ascending=False).index
print('2. PHASE (test, ensemble; mean over patients of the per-patient-phase Dice)\n', ph.loc[order].round(3).to_string())
fr = {p: friedmanchisquare(*[PP.xs(p, level='phase')[m].values for m in ABL]).pvalue for p in ['P', 'C1', 'C2', 'C3']}
print('Friedman across the 5 ablation models, per phase:', {k: f'{v:.2g}' for k, v in fr.items()})
pr = []
for b in ['r50', 'r50_cbam']:
    for p in ['P', 'C1', 'C2', 'C3']:
        x = PP.xs(p, level='phase'); dd = (x['r50_cbam_aspp'] - x[b]).dropna()
        pr.append(dict(phase=p, vs=b, n=len(dd), diff=dd.mean(), better=f'{(dd > 0).sum()}/{len(dd)}', p=wilcoxon(dd).pvalue))
pr = pd.DataFrame(pr); pr['p_holm'] = pr.groupby('vs').p.transform(holm)
print('r50_cbam_aspp vs reference, per phase (Wilcoxon over patients, Holm over the 4 phases)\n', pr.round(4).to_string())
x = PP['r50_cbam_aspp'].unstack(); print('phase effect within r50_cbam_aspp (Friedman over patients with all 4 phases):',
      f"p={friedmanchisquare(*[x[c].dropna().reindex(x.dropna().index) for c in ['P', 'C1', 'C2', 'C3']]).pvalue:.2g}, n={len(x.dropna())}\n")
ph.to_csv(os.path.join(OUT, 'phase_test.csv')); pr.to_csv(os.path.join(OUT, 'phase_tests.csv'), index=False)

# 3. failure analysis: slice descriptors from the ground-truth masks
cache = os.path.join(OUT, 'test_slice_morph.csv')
if os.path.exists(cache):
    M = pd.read_csv(cache)
else:
    idx = {f.split('_', 1)[1]: f for f in os.listdir(MASKS)}
    rows = []
    for f in base.file:
        g = np.load(os.path.join(MASKS, idx[f.split('_', 1)[1]])) > 0
        lab, n = label(g)
        area = g.sum(); per = (g & ~np.pad(g, 1)[2:, 1:-1] | g & ~np.pad(g, 1)[:-2, 1:-1] | g & ~np.pad(g, 1)[1:-1, 2:] | g & ~np.pad(g, 1)[1:-1, :-2]).sum()
        big = np.bincount(lab.ravel())[1:].max() if n else 0
        rows.append(dict(file=f, n_comp=n, largest_px=big, circularity=4 * np.pi * area / max(per, 1) ** 2))
    M = pd.DataFrame(rows); M.to_csv(cache, index=False)
F = base.merge(M, on='file')
F['subtype'] = F.patient_id.map(sp)
F['size'] = pd.cut(F.gt_px, [0, 100, 500, 1500, 1e9], right=False, labels=['<100 px', '100-499', '500-1499', '>=1500'])
F['lesions'] = np.where(F.n_comp > 1, 'multifocal', 'solitary')
F['shape'] = pd.cut(F.circularity, [0, .5, .75, 10], labels=['irregular (<0.5)', 'intermediate', 'round (>=0.75)'])
models = [m for m in dict.fromkeys(ABL + ENC) if m in D]
res = []
for ax in ['size', 'lesions', 'shape', 'subtype', 'phase']:
    for lv, g in F.groupby(ax, observed=True):
        r = dict(axis=ax, level=lv, slices=len(g), patients=g.patient_id.nunique())
        for m in models:
            d = D[m].loc[g.index]
            r[f'{m}|dice'] = d.Dice.mean(); r[f'{m}|empty'] = 100 * d.empty_pred.mean(); r[f'{m}|fail'] = 100 * (d.Dice < .2).mean()
        res.append(r)
R = pd.DataFrame(res)
for k, lab_ in [('dice', 'mean slice Dice'), ('empty', 'empty prediction %'), ('fail', 'Dice < 0.2 %')]:
    t = R[['axis', 'level', 'slices'] + [f'{m}|{k}' for m in models]].rename(columns=lambda c: c.split('|')[0])
    print(f'3. FAILURE ANALYSIS, {lab_} (test, ensemble)\n', t.round(3 if k == 'dice' else 1).to_string(index=False), '\n')
R.to_csv(os.path.join(OUT, 'fail_test.csv'), index=False)
# consistency of the gain: proposed minus baseline per category, slice-level paired difference with bootstrap CI over patients
rng = np.random.default_rng(0); gain = []
for ax in ['size', 'lesions', 'shape', 'subtype', 'phase']:
    for lv, g in F.groupby(ax, observed=True):
        dd = (D['r50_cbam_aspp'].Dice - D['r50'].Dice).loc[g.index].groupby(g.patient_id).mean()
        bs = [rng.choice(dd.values, len(dd)).mean() for _ in range(2000)]
        gain.append(dict(axis=ax, level=lv, patients=len(dd), gain=dd.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5)))
G = pd.DataFrame(gain); G.to_csv(os.path.join(OUT, 'fail_gain.csv'), index=False)
print('gain of r50_cbam_aspp over r50 per category (mean of per-patient differences, 95% bootstrap CI)\n', G.round(3).to_string(index=False))
