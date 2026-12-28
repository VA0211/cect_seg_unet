"""Lockbox test summary (56 patients), read from test/<MODEL>/test_results_{f0..f4,ensemble}.csv as written
by test_cv.py. Main number per model = 5-fold ensemble; fold models give mean +/- SD.
Paired Wilcoxon on ensemble patient Dice vs r50 and vs r50_cbam_aspp, Holm within each reference.
Usage: python summary_test.py [test_dir]   (default $CECT_RESULTS/test) -> prints and writes out/test_*.csv"""
from paths import CODE, SPLIT, ROOT, RUNS, NPY, OUT
import glob, os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
R2 = ROOT
TEST = sys.argv[1] if len(sys.argv) > 1 else os.path.join(R2, 'test')
sp = pd.read_csv(SPLIT).set_index('patient_id').tumor_type
M = sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(os.path.join(TEST, '*', 'test_results_ensemble.csv')))
rows, P, D = [], {}, {}
for m in M:
    r = {'model': m}
    for n in ['f0', 'f1', 'f2', 'f3', 'f4', 'ensemble']:
        f = os.path.join(TEST, m, f'test_results_{n}.csv')
        if not os.path.exists(f): continue
        d = pd.read_csv(f); pm = d.groupby('patient_id')[['Dice', 'IoU', 'HD95', 'Precision', 'Sensitivity']].mean()
        r[n] = pm.Dice.mean()
        if n == 'ensemble':
            P[m], D[m] = pm.Dice, d
            r.update(IoU=pm.IoU.mean(), HD95_px=pm.HD95.mean(), prec=pm.Precision.mean(), sens=pm.Sensitivity.mean(),
                     slice_dice=d.Dice.mean(), empty_pct=100 * d.empty_pred.mean(), n_pat=len(pm), n_slices=len(d))
    rows.append(r)
T = pd.DataFrame(rows).set_index('model')
fc = [c for c in ['f0', 'f1', 'f2', 'f3', 'f4'] if c in T]
T['folds_mean'], T['folds_SD'] = T[fc].mean(1), T[fc].std(1)
P = pd.DataFrame(P); assert P.notna().all().all(), 'models were tested on different patients'
rng = np.random.default_rng(0)
T['ens_CI'] = [('%.3f-%.3f' % tuple(np.percentile([rng.choice(P[m], len(P)).mean() for _ in range(5000)], [2.5, 97.5]))) for m in T.index]
T = T.sort_values('ensemble', ascending=False)
print(f'models: {len(T)} | test patients {len(P)}\n', T.round(3).to_string())

def holm(p):
    o = p.sort_values(); adj = np.maximum.accumulate([(len(p) - i) * v for i, v in enumerate(o)]).clip(max=1)
    return pd.Series(adj, index=o.index)[p.index]
C = []
for base in [b for b in ['r50', 'r50_cbam_aspp'] if b in P]:
    t = pd.DataFrame({m: dict(base=base, diff=(P[m] - P[base]).mean(), better=f'{(P[m] > P[base]).sum()}/{len(P)}',
                              p=wilcoxon(P[m] - P[base]).pvalue) for m in T.index if m != base}).T
    t['p'] = t.p.astype(float); t['p_holm'] = holm(t.p); C.append(t)
C = pd.concat(C) if C else pd.DataFrame()
print('\npaired by patient, ensemble\n', C.to_string(float_format=lambda v: f'{v:.4f}'))
S = P.groupby(sp).mean().T.loc[T.index]
print('\nsubtype\n', S.round(3).to_string())
bins = [0, 100, 500, 1500, 1e9]
Z = pd.DataFrame({m: d.groupby(pd.cut(d.gt_px, bins, right=False), observed=True).Dice.mean() for m, d in D.items()}).T.loc[T.index]
print('\nlesion size in px (slice mean)\n', Z.round(3).to_string())
H = pd.DataFrame({m: d.groupby('phase').Dice.mean() for m, d in D.items()}).T.loc[T.index]
print('\nphase (slice mean)\n', H.round(3).to_string())
os.makedirs(OUT, exist_ok=True)
for k, v in dict(test_summary=T, test_paired=C, test_subtype=S, test_size=Z, test_phase=H, test_patient_dice=P).items():
    v.to_csv(os.path.join(OUT, k + '.csv'))
