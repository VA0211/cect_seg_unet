"""nnU-Net 2D (1000 epochs, 5-fold) against the ten configurations: lockbox test and cross-validation.
Same metrics as test_analysis.py. Writes out/nnunet_*.csv"""
from paths import CODE, SPLIT, ROOT, RUNS, NPY, OUT
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon
R = ROOT
MODELS = ['r50', 'effb3', 'swin_t', 'mambavision_t', 'r50_unet', 'vanilla_unet', 'r50_se', 'r50_cbam', 'r50_aspp', 'r50_cbam_aspp']
rng = np.random.default_rng(1337)
def ci(x, n=5000): x = np.asarray(x); return np.percentile(rng.choice(x, (n, len(x))).mean(1), [2.5, 97.5])
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty(len(p)); run = 0
    for i, k in enumerate(o): run = max(run, (len(p) - i) * p[k]); adj[k] = min(1, run)
    return adj
def load(m, k): return pd.read_csv((R / 'nnunet/nnunet_2d' if m == 'nnunet' else R / 'test' / m) / f'test_results_{k}.csv')
def summ(d):
    d = d.assign(H=np.where(d.empty_pred == 1, 362, d.HD95)); g = d.groupby('patient_id'); p = g[['Dice', 'IoU', 'HD95', 'H', 'Precision', 'Sensitivity']].mean()
    return p.mean().to_dict() | dict(empty=100 * d.empty_pred.mean(), slice_mean=d.Dice.mean())
E = {m: load(m, 'ensemble') for m in ['nnunet'] + MODELS}
ref = E['r50']
for m, d in E.items():
    assert (d.file == ref.file).all() and (d.gt_px == ref.gt_px).all(), m
assert len(ref) == 10386 and ref.patient_id.nunique() == 56
rows = []
for m, d in E.items():
    f = [load(m, f'f{k}').groupby('patient_id').Dice.mean().mean() for k in range(5)]
    lo, hi = ci(d.groupby('patient_id').Dice.mean()); rows.append(dict(model=m, fold_mean=np.mean(f), fold_sd=np.std(f, ddof=1), **summ(d), lo=lo, hi=hi))
T = pd.DataFrame(rows).set_index('model'); print(T.round(3).to_string())
P = pd.DataFrame({m: d.groupby('patient_id').Dice.mean() for m, d in E.items()})
def paired(P, base='nnunet'):
    o = []
    for m in MODELS:
        x = P[m] - P[base]; lo, hi = ci(x); o.append(dict(model=m, diff=x.mean(), lo=lo, hi=hi, better=(x > 0).sum(), n=len(x), p=wilcoxon(x).pvalue))
    o = pd.DataFrame(o); o['p_holm'] = holm(o.p); return o
C = paired(P); print('\nTEST model minus nnU-Net\n', C.round(4).to_string())
b = pd.cut(ref.gt_px, [0, 100, 500, 1500, 1e9], right=False)
sp = pd.read_csv(SPLIT).set_index('patient_id').tumor_type
K = ['nnunet', 'r50', 'r50_cbam', 'r50_cbam_aspp']
print('\nsize: Dice / empty%'); print(pd.DataFrame({m: E[m].groupby(b, observed=True).Dice.mean().round(3).astype(str) + ' / ' + (100 * E[m].groupby(b, observed=True).empty_pred.mean()).round(1).astype(str) for m in K}))
print('\nphase'); print(pd.DataFrame({m: E[m].groupby(['phase', 'patient_id']).Dice.mean().groupby('phase').mean() for m in K}).round(3))
print('\nsubtype'); print(P[K].groupby(sp).mean().round(3))
V = {}
v = pd.concat([pd.read_csv(R / f'nnunet/nnunet_2d_val/test_results_nnunet_2d_f{k}.csv').assign(fold=k) for k in range(5)])
f = v.groupby(['fold', 'patient_id']).Dice.mean().groupby('fold').mean(); nn = v.groupby('patient_id').Dice.mean()
O = pd.read_csv(OUT / 'cv_oof_patient_dice.csv', index_col=0); O['nnunet'] = nn; assert O.notna().all().all() and len(O) == 222 == len(nn)
print('\nCV folds', f.round(3).tolist(), f'{f.mean():.3f} ± {f.std():.3f}')
CV = paired(O); print(CV.round(4).to_string()); s = summ(v); print({k: round(x, 3) for k, x in s.items()})
T.to_csv(OUT / 'nnunet_test_summary.csv'); C.to_csv(OUT / 'nnunet_test_paired.csv', index=False); CV.to_csv(OUT / 'nnunet_cv_paired.csv', index=False)
