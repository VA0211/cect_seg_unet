"""Quantitative Grad-CAM (gradcam.zip) merged with the test results of the same fold model.
Deletion is a relative drop of the tumour score, unstable when the score is near 0 (empty predictions), so it is reported on
slices with a prediction only, as medians and as the share of slices where removing the top-k% CAM pixels hurts more than random."""
from paths import CODE, SPLIT, ROOT, RUNS, NPY, OUT
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon, spearmanr
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
R = pd.read_csv(ROOT / 'gradcam/gradcam/gradcam_slices.csv.gz')
print('rows', len(R), 'slices per model-fold-layer', R.groupby(['model', 'fold', 'layer']).size().unique(), '| patients', R.patient_id.nunique())
T = pd.concat([pd.read_csv(ROOT / f'test/{m}/test_results_f{k}.csv').assign(model=m, fold=k) for m in R.model.unique() for k in range(5)])
R = R.merge(T[['model', 'fold', 'file', 'Dice', 'Precision', 'empty_pred', 'gt_px']], on=['model', 'fold', 'file'], how='left', validate='m:1')
print('unmatched', R.Dice.isna().sum(), '| empty flag agrees', round((R.pred_empty.astype(bool) == R.empty_pred.astype(bool)).mean(), 5), '| NaN epg', R.epg.isna().sum())
R['group'] = np.select([R.empty_pred == 1, R.Dice < .2, R.Dice >= .5], ['missed (empty)', 'failure (<0.2)', 'success (>=0.5)'], 'partial')
R['pg'] = R.pg.astype(float)
ne = R[R.empty_pred == 0].copy()
for k in (5, 10, 20): ne[f'win_{k}'] = np.where(ne[f'del_top_{k}'].notna(), (ne[f'del_top_{k}'] > ne[f'del_rand_{k}']).astype(float), np.nan)

def pat(d, c): return d.groupby(['layer', 'model', 'patient_id', 'fold'])[c].mean().groupby(['layer', 'model', 'patient_id']).mean()
S = pd.concat([pat(R, c).groupby(['layer', 'model']).mean().rename(c) for c in ['epg', 'epg_ratio', 'pg', 'stab_cos']] +
              [ne.groupby(['layer', 'model'])[c].median().rename(c + '_median') for c in ['del_top_5', 'del_rand_5', 'del_top_10', 'del_rand_10', 'del_top_20', 'del_rand_20', 'epg_ratio']] +
              [ne.groupby(['layer', 'model'])[f'win_{k}'].mean().rename(f'top_worse_than_random_{k}') for k in (5, 10, 20)], axis=1)
S.to_csv(OUT / 'gradcam_table.csv'); print(S.round(3).T.to_string())
print('deletion n (non-empty)', ne[ne.layer == 'decoder'].groupby('model').del_top_5.count().to_dict())

rng = np.random.default_rng(1337); c = []
for lay in ['bottleneck', 'decoder']:
    for m in ['epg', 'pg', 'stab_cos']:
        w = pat(R, m)[lay]
        for a, b in [('r50_cbam', 'r50'), ('r50_cbam_aspp', 'r50'), ('r50_cbam_aspp', 'r50_cbam')]:
            d = (w[a] - w[b]).dropna(); bs = rng.choice(d.values, (5000, len(d))).mean(1)
            c.append(dict(layer=lay, metric=m, cmp=f'{a} - {b}', n=len(d), diff=d.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p=wilcoxon(d).pvalue))
C = pd.DataFrame(c)
def holm(p):
    o = np.argsort(p.values); a = np.empty(len(p)); r = 0
    for i, j in enumerate(o): r = max(r, (len(p) - i) * p.values[j]); a[j] = min(1, r)
    return a
C['p_holm'] = C.groupby('layer').p.transform(holm); C.to_csv(OUT / 'gradcam_tests.csv', index=False); print(C.round(4).to_string(index=False))
G = R.groupby(['layer', 'model', 'group']).agg(n=('epg', 'size'), epg=('epg', 'mean'), pg=('pg', 'mean'), stab=('stab_cos', 'mean'), gt_px=('gt_px', 'median')).round(3)
G.to_csv(OUT / 'gradcam_groups.csv'); print(G.to_string())
for lay in ['bottleneck', 'decoder']:
    x = ne[ne.layer == lay]; print(lay, 'Spearman EPG vs Dice / Precision (non-empty):', {m: tuple(round(spearmanr(g.epg, g[q], nan_policy='omit')[0], 3) for q in ('Dice', 'Precision')) for m, g in x.groupby('model')})
