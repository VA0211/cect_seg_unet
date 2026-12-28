"""3D / false-positive analysis of eval3d.zip (5-fold ensembles of r50, r50_cbam, r50_cbam_aspp).

All NIfTI headers carry a placeholder spacing of 1 x 1 x 1, so eval3d's "*_mm" columns are distances in
original-grid voxels (512 x 512 in-plane pixels, slice index in z) and "*_ml" columns are original voxels / 1000.
Primary variant is "raw" (prediction not restricted to the liver mask). P0231_C3 failed (mask/CT shape mismatch)
and is excluded, leaving 223 test volumes of 56 patients.
"""
from paths import CODE, SPLIT, ROOT, RUNS, NPY, OUT
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon


v = pd.read_csv(ROOT / 'eval3d' / 'eval3d' / 'volumes.csv')
v = v.rename(columns={'hd95_mm': 'hd95_vox', 'assd_mm': 'assd_vox'})
for c in ['gt_ml', 'pred_ml', 'fp_ml']:
    v[c.replace('_ml', '_kvox')] = v[c]  # thousand original voxels
MODELS = ['r50', 'r50_cbam', 'r50_cbam_aspp']
rng = np.random.default_rng(1337)


def boot_ci(x, n=5000):
    x = np.asarray(x); b = rng.choice(x, (n, len(x))).mean(1)
    return np.percentile(b, [2.5, 97.5])


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k]); adj[k] = min(1, run)
    return adj


rows, comps = [], []
for var in ['raw', 'liver']:
    t = v[(v.variant == var) & (v.group == 'test')]
    cn = v[(v.variant == var) & (v.group == 'CN')]
    pat = {}
    for m in MODELS:
        a = t[t.model == m]; c = cn[cn.model == m]
        ne = a[a.pred_ml > 0]
        pdice = a.groupby('patient_id').dice3d.mean(); pat[m] = pdice
        lo, hi = boot_ci(pdice)
        rows.append(dict(
            variant=var, model=m, n_vol=len(a), n_pat=a.patient_id.nunique(),
            dice3d_vol=a.dice3d.mean(), dice3d_pat=pdice.mean(), ci_lo=lo, ci_hi=hi,
            empty_vol=(a.pred_ml == 0).mean(),
            hd95_vox_median=ne.hd95_vox.median(), hd95_vox_mean=ne.hd95_vox.mean(),
            assd_vox_median=ne.assd_vox.median(),
            lesion_sens=a.detected.sum() / a.gt_lesions.sum(),
            fp_comps_vol_median=a.fp_comps.median(), fp_comps_vol_mean=a.fp_comps.mean(),
            fp_kvox_vol_median=a.fp_kvox.median(),
            free_slice_fp_rate=a.free_slices_with_pred.sum() / a.free_slices.sum(),
            cn_any_pred=(c.pred_ml > 0).mean(), cn_fp_comps_median=c.fp_comps.median(),
            cn_fp_kvox_median=c.fp_kvox.median(),
            cn_slice_fp_rate=c.free_slices_with_pred.sum() / c.free_slices.sum(),
        ))
    for base in ['r50', 'r50_cbam']:
        d = (pat['r50_cbam_aspp'] - pat[base]).dropna()
        comps.append(dict(variant=var, metric='dice3d_pat', vs=base, n=len(d), diff=d.mean(),
                          better=f'{(d > 0).sum()}/{len(d)}', p=wilcoxon(d).pvalue))
    # FP comparisons on CN subjects (per subject fp components) and test tumour-free slice rate per volume
    for base in ['r50', 'r50_cbam']:
        x = cn[cn.model == 'r50_cbam_aspp'].set_index(['patient_id', 'phase']).fp_comps
        y = cn[cn.model == base].set_index(['patient_id', 'phase']).fp_comps
        d = (x - y).dropna()
        comps.append(dict(variant=var, metric='cn_fp_comps', vs=base, n=len(d), diff=d.mean(),
                          better=f'{(d < 0).sum()}/{len(d)} fewer', p=wilcoxon(d).pvalue if (d != 0).any() else 1))
S = pd.DataFrame(rows); C = pd.DataFrame(comps)
C['p_holm'] = C.groupby(['variant', 'metric']).p.transform(holm)
S.to_csv(OUT / 'eval3d_summary.csv', index=False); C.to_csv(OUT / 'eval3d_tests.csv', index=False)

# per subtype and phase, raw
t = v[(v.variant == 'raw') & (v.group == 'test')]
sub = t.groupby(['cancer_type', 'model']).dice3d.mean().unstack().round(3)
ph = t.groupby(['phase', 'model']).dice3d.mean().unstack().round(3)
# FP size: how many FP components are tiny (only aggregate per volume is stored, so report fp voxels per component)
t2 = t[t.fp_comps > 0].assign(kvox_per_fp=lambda d: d.fp_kvox / d.fp_comps)
fpsize = t2.groupby('model').kvox_per_fp.median()
gl = v[(v.variant == 'raw') & (v.group == 'test') & (v.model == 'r50')]
liv = dict(gt_in_liver_mask_mean=gl.gt_in_liver_mask.mean(), gt_in_liver_mask_median=gl.gt_in_liver_mask.median(),
           gt_in_liver_filled_mean=gl.gt_in_liver_filled.mean(),
           vol_below_50pct=(gl.gt_in_liver_mask < 0.5).sum(), n=len(gl))
pd.concat([sub, ph]).to_csv(OUT / 'eval3d_subtype_phase.csv')

pd.set_option('display.width', 250)
print(S.round(3).T.to_string())
print('\npaired tests (cbam_aspp minus base; patient-level 3D Dice, CN fp components)\n', C.round(4).to_string(index=False))
print('\n3D Dice by subtype / phase (raw)\n', sub, '\n', ph)
print('\nmedian FP component size (thousand original voxels):\n', fpsize.round(3))
print('\nGT tumour voxels inside liver mask (test, raw):', {k: round(float(x), 3) for k, x in liv.items()})
