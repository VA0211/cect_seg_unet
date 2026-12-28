"""Models trained on the portal venous phase only (_C2) vs all-phase models, both on the C2 slices of the 56 test patients."""
from paths import CODE, SPLIT, ROOT, RUNS, NPY, OUT
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon
R = ROOT
rng = np.random.default_rng(1337); ci = lambda x: np.percentile(rng.choice(np.asarray(x), (5000, len(x))).mean(1), [2.5, 97.5])
def new(m, k): return pd.read_csv(next(p for p in (R / 'c2_test').rglob(f'test_results_{k}.csv') if p.parent.name == m + '_C2'))
def old(m, k): d = pd.read_csv(R / 'test' / m / f'test_results_{k}.csv'); return d[d.phase == 'C2'].reset_index(drop=True)
pt = lambda d: d.groupby('patient_id').Dice.mean()
rows, P = [], {}
for m in ['r50', 'r50_cbam_aspp']:
    for tag, g in [('all', old), ('C2', new)]:
        e = g(m, 'ensemble'); r = old('r50', 'ensemble'); assert len(e) == 2869 and e.patient_id.nunique() == 56 and (e.file == r.file).all() and (e.gt_px == r.gt_px).all()
        f = [pt(g(m, f'f{k}')).mean() for k in range(5)]; P[m, tag] = pt(e); lo, hi = ci(pt(e))
        rows.append(dict(model=m, train=tag, fold=np.mean(f), sd=np.std(f, ddof=1), dice=pt(e).mean(), lo=lo, hi=hi, empty=100 * e.empty_pred.mean(), HD95=e.groupby('patient_id').HD95.mean().mean()))
T = pd.DataFrame(rows); print(T.round(3).to_string()); T.to_csv(OUT / 'c2_test_summary.csv', index=False)
c = []
for a, b in [(('r50', 'C2'), ('r50', 'all')), (('r50_cbam_aspp', 'C2'), ('r50_cbam_aspp', 'all')), (('r50_cbam_aspp', 'C2'), ('r50', 'C2'))]:
    x = P[a] - P[b]; lo, hi = ci(x); c.append(dict(a='/'.join(a), b='/'.join(b), diff=x.mean(), lo=lo, hi=hi, better=(x > 0).sum(), p=wilcoxon(x).pvalue))
C = pd.DataFrame(c); q = np.sort(C.p[:2]); C['p_holm2'] = [min(1, max(2 * q[0], q[1])) if p == q[1] else min(1, 2 * p) for p in C.p[:2]] + [np.nan]
print(C.round(4).to_string()); C.to_csv(OUT / 'c2_test_paired.csv', index=False)
