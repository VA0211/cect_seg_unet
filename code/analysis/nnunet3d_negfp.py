"""nnU-Net 3D (fold 0 only) on the test set and validation fold 0; false positives on tumour-free dev slices (old vs _neg)."""
from paths import CODE, SPLIT, ROOT, RUNS, NPY, OUT
import glob, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon
from nnunet_analysis import R, MODELS, ci, holm, summ, load
t3 = pd.read_csv(R / 'nnunet3d/test_results_f0.csv'); pt = lambda d: d.groupby('patient_id').Dice.mean()
ref = load('r50', 'f0'); assert (t3.file == ref.file).all() and (t3.gt_px == ref.gt_px).all() and len(t3) == 10386
s = summ(t3); lo, hi = ci(pt(t3)); print('\n#### 3D TEST', {k: round(v, 3) for k, v in s.items()}, 'CI', lo.round(3), hi.round(3))
o = []
for k in ['f0', 'ensemble']:
    q = []
    for m in ['nnunet'] + MODELS:
        d = load(m, k); assert (d.file == t3.file).all(); x = pt(t3) - pt(d); l, h = ci(x)
        q.append(dict(cmp=k, model=m, dice=pt(d).mean(), diff=x.mean(), lo=l, hi=h, better=(x > 0).sum(), p=wilcoxon(x).pvalue))
    q = pd.DataFrame(q); q['p_holm'] = holm(q.p); o.append(q)
O = pd.concat(o); O.to_csv(OUT / 'nn3d_test_paired.csv', index=False); print(O.to_string(float_format=lambda v: f'{v:.3g}'))
b = pd.cut(t3.gt_px, [0, 100, 500, 1500, 1e9], right=False); A = load('r50_cbam_aspp', 'f0')
print(pd.DataFrame({n: d.groupby(b, observed=True).Dice.mean().round(3).astype(str) + ' / ' + (100 * d.groupby(b, observed=True).empty_pred.mean()).round(1).astype(str) for n, d in [('3D', t3), ('cbam_aspp f0', A), ('nn2D f0', load('nnunet', 'f0'))]}))
v = {'3D': pd.read_csv(R / 'dev_fp/test_results_nnunet_3d_fullres_f0.csv'), '2D': pd.read_csv(R / 'dev_fp/test_results_nnunet_2d_f0.csv')}
for m in ['r50_cbam_aspp', 'r50']: v[m] = pd.read_csv(glob.glob(str(RUNS / f'{m}/f0/val_eval/test_results_*.csv'))[0])
print('VAL f0'); 
for k, d in v.items():
    assert set(d.file) == set(v['3D'].file); x = pt(v['3D']) - pt(d); print(k, round(pt(d).mean(), 3), 'empty', round(100 * d.empty_pred.mean(), 1), 'diff', x.mean().round(3), ci(x).round(3) if k != '3D' else '', wilcoxon(x).pvalue if k != '3D' else '')
g = pd.read_csv(R / 'dev_fp/slice_gaps.csv'); print('gaps', (g.gaps > 0).sum(), len(g))
N = pd.read_csv(R / 'dev_fp/neg_slices_per_slice.csv'); N['fp'] = N.pred_px > 0; print('\n#### NEG', N.groupby('model').size().to_dict(), N.patient_id.nunique())
sp = pd.read_csv(SPLIT).set_index('patient_id'); assert (N.patient_id.map(sp.role) == 'dev').all() and (N.fold == N.patient_id.map(sp.fold)).all()
f = 100 * N.groupby(['model', 'fold']).fp.mean().unstack(); f['mean'] = f[range(5)].mean(1); f['sd'] = f[range(5)].std(1); f['pooled'] = 100 * N.groupby('model').fp.mean(); f['med_px'] = N[N.fp].groupby('model').pred_px.median(); print(f.round(1)); f.to_csv(OUT / 'neg_fp_dev.csv')
P = 100 * N.groupby(['model', 'patient_id']).fp.mean().unstack(0)
for a in ['r50', 'r50_cbam_aspp']: x = P[a + '_neg'] - P[a]; print(a, 'patient-mean', P[a].mean().round(1), '->', P[a + '_neg'].mean().round(1), 'diff', x.mean().round(1), ci(x).round(1), 'lower in', (x < 0).sum(), len(x), wilcoxon(x).pvalue)
