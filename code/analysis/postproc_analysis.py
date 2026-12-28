"""Post-processing results (postproc.zip): integrity checks, then baseline vs dice rule vs sens rule on test and CN."""
from paths import CODE, SPLIT, ROOT, RUNS, NPY, OUT
import sys, json, glob
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon
sys.path.insert(0, str(CODE / 'evaluation'))
import postproc as P
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
R = ROOT / 'postproc' / 'postproc'
D = P.read_parts(glob.glob(str(R / 'dev_part*.csv')), 'dev'); F = pd.read_csv(R / 'final.csv')
sel = json.load(open(R / 'selected.json'))
print('errors:', open(glob.glob(str(R / '*_errors*.csv'))[0]).read())
print('dev volumes/patients', D.groupby(['patient_id', 'phase']).ngroups, D.patient_id.nunique(), '| rows per volume', D.groupby(['patient_id', 'phase']).size().unique())
print(F.groupby('group').apply(lambda g: pd.Series(dict(volumes=g.groupby(['patient_id', 'phase']).ngroups, patients=g.patient_id.nunique()))))
T, s2 = P.select(D); assert s2 == sel; print('selection reproduced from dev: OK')
E = pd.read_csv(ROOT / 'eval3d' / 'eval3d' / 'volumes.csv'); E = E[E.variant == 'raw']
k = ['model', 'patient_id', 'phase']; M = F[F.rule == 'baseline'].merge(E, on=k, suffixes=('', '_e'))
print('baseline vs eval3d, n', len(M), 'max abs diff:', {a: float(np.nanmax(np.abs(M[a] - M[b]))) for a, b in
      [('dice3d', 'dice3d_e'), ('fp_comps', 'fp_comps_e'), ('detected', 'detected_e'), ('free_slices_with_pred', 'free_slices_with_pred_e'), ('hd95_vox', 'hd95_mm'), ('assd_vox', 'assd_mm')]})

rng = np.random.default_rng(1337)
def ci(x): x = np.asarray(x); return np.percentile(rng.choice(x, (5000, len(x))).mean(1), [2.5, 97.5])
def holm(p):
    p = np.asarray(p); o = np.argsort(p); a = np.empty(len(p)); r = 0
    for i, j in enumerate(o): r = max(r, (len(p) - i) * p[j]); a[j] = min(1, r)
    return a
rows = []
for (g, m, r), x in F.groupby(['group', 'model', 'rule']):
    q = P.rates(x).to_dict(); q.update(group=g, model=m, rule=r, fp_vox_median=x.pred_vox.median() if g == 'CN' else np.nan)
    if g == 'test':
        pt = x.groupby('patient_id').dice3d.mean(); q['ci_lo'], q['ci_hi'] = ci(pt)
        q.update(empty_vol=(x.pred_vox == 0).mean(), hd95_median=x.hd95_vox.median(), assd_median=x.assd_vox.median())
    else:  # subject-level specificity: no prediction in any phase
        q['subj_clean'] = (x.groupby('patient_id').pred_vox.sum() == 0).mean()
    rows.append(q)
S = pd.DataFrame(rows).set_index(['group', 'model', 'rule']); S.to_csv(OUT / 'postproc_summary.csv')
print(S.round(3).to_string())
t = F[F.group == 'test']; W = t.groupby(['model', 'rule', 'patient_id']).dice3d.mean()
c = []
def cmp(fam, a, b, la):
    d = W[a] - W[b]; lo, hi = ci(d); c.append(dict(family=fam, cmp=la, diff=d.mean(), lo=lo, hi=hi, better=f'{(d > 0).sum()}/{len(d)}', p=wilcoxon(d).pvalue if (d != 0).any() else 1))
for m in sel:
    for r in ['dice', 'sens']: cmp('rule vs baseline', (m, r), (m, 'baseline'), f'{m} {r}')
for r in ['baseline', 'dice', 'sens']:
    for b in ['r50', 'r50_cbam']: cmp('cbam_aspp vs', ('r50_cbam_aspp', r), (b, r), f'{r}: vs {b}')
C = pd.DataFrame(c); C['p_holm'] = C.groupby('family').p.transform(holm); C.to_csv(OUT / 'postproc_tests.csv', index=False)
print(C.round(4).to_string(index=False))
# who loses lesions: detection by GT size of the volume
x = t.assign(size=pd.cut(t.gt_vox, [0, 2000, 10000, 1e9], labels=['<2k', '2-10k', '>10k'])).groupby(['size', 'model', 'rule'], observed=True)[['detected', 'gt_lesions']].sum()
print((x.detected / x.gt_lesions).unstack('rule').round(3), '\n', t[(t.rule == 'baseline') & (t.model == 'r50')].assign(size=lambda q: pd.cut(q.gt_vox, [0, 2000, 10000, 1e9])).groupby('size', observed=True).agg(n=('dice3d', 'size'), les=('gt_lesions', 'sum')))
