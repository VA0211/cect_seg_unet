"""Cross-fold summary of all 5-fold runs (validation folds only; the lockbox test is untouched).
Each dev patient is in exactly one validation fold, so the 5 val folds together give one
out-of-fold Dice per patient (222 patients). Checkpoints were picked on the same folds, so
numbers are a bit optimistic. Usage: python summary_cv.py   -> prints and writes out/"""
from paths import CODE, SPLIT, ROOT, RUNS, NPY, OUT
import glob, json, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
R2 = ROOT
sp = pd.read_csv(SPLIT).set_index('patient_id').tumor_type
KEYS = ['arch', 'encoder', 'decoder_attn', 'aspp']   # allowed to differ between models
rows, pat, proto = [], {}, {}
for f in sorted(glob.glob(os.path.join(RUNS, '[!_]*', 'f[0-4]', 'summary.json'))):
    run, fold = f.split(os.sep)[-3], int(f.split(os.sep)[-2][1])
    s = json.load(open(f)); a = s['args']
    d = pd.read_csv(glob.glob(os.path.join(os.path.dirname(f), 'val_eval', 'test_results_*.csv'))[0])
    pm = d.groupby('patient_id')[['Dice', 'IoU', 'HD95', 'Precision', 'Sensitivity']].mean()
    host = 'server' if a['data_root'].startswith('/workspace') else 'kaggle'
    rows.append(dict(run=run, fold=fold, host=host, patDice=pm.Dice.mean(), IoU=pm.IoU.mean(), HD95=pm.HD95.mean(),
                     prec=pm.Precision.mean(), sens=pm.Sensitivity.mean(), slice=d.Dice.mean(), empty=100 * d.empty_pred.mean(),
                     epochs=s['epochs_run'], best_ep=s['best_epoch'], status=s['status'], hours=s['hours'], params_M=s['params_M']))
    pat.setdefault(run, []).append(pm.Dice)
    proto[(run, fold)] = {k: v for k, v in a.items() if k not in KEYS + ['data_root', 'out_dir', 'fold', 'workers', 'cache', 'resume', 'time_limit_h', 'data_parallel', 'device']}
R = pd.DataFrame(rows)
ref = next(iter(proto.values()))
diff = {k: {x: (v.get(x), ref.get(x)) for x in set(v) | set(ref) if v.get(x) != ref.get(x)} for k, v in proto.items()}
diff = {k: v for k, v in diff.items() if v}
print('runs:', len(R), '| protocol differences:', diff or 'none')
print(R.pivot(index='run', columns='fold', values='host').to_string(), '\n')
P = pd.DataFrame({k: pd.concat(v) for k, v in pat.items()})
assert P.notna().all().all() and len(P) == 222, P.shape
order = P.mean().sort_values(ascending=False).index
T = R.pivot(index='run', columns='fold', values='patDice').loc[order]
T['mean'], T['SD_folds'] = T.mean(1), T[[0, 1, 2, 3, 4]].std(1)
rng = np.random.default_rng(0)
T['OOF_222'] = P.mean()
ci = {k: np.percentile([rng.choice(P[k], 222).mean() for _ in range(5000)], [2.5, 97.5]) for k in order}
T['CI'] = [f'{ci[k][0]:.3f}-{ci[k][1]:.3f}' for k in order]
for c in ['IoU', 'HD95', 'prec', 'sens', 'empty', 'epochs', 'hours']:
    T[c] = R.groupby('run')[c].mean()
print('patient Dice per validation fold; mean/SD over folds; OOF = all 222 dev patients\n', T.round(3).to_string())

def holm(p):
    p = pd.Series(p); o = p.sort_values(); m = len(p)
    adj = np.maximum.accumulate([(m - i) * v for i, v in enumerate(o)]).clip(max=1)
    return pd.Series(adj, index=o.index)[p.index]
out = []
for base in ['r50', 'r50_cbam_aspp']:
    t = {}
    for k in order:
        if k == base: continue
        x = P[k] - P[base]; fx = (T.loc[k, [0, 1, 2, 3, 4]] - T.loc[base, [0, 1, 2, 3, 4]])
        t[k] = dict(base=base, diff=x.mean(), better_pat=f'{(x > 0).sum()}/222', better_folds=f'{(fx > 0).sum()}/5', p=wilcoxon(x).pvalue)
    t = pd.DataFrame(t).T; t['p_holm'] = holm(t.p.astype(float)); out.append(t)
C = pd.concat(out)
print('\npaired by patient (Wilcoxon, Holm within each reference)\n', C.to_string(float_format=lambda v: f'{v:.4f}'))
S = P.groupby(sp).mean().T.loc[order]
print('\nsubtype (OOF patient Dice)\n', S.round(3).to_string())
os.makedirs(OUT, exist_ok=True)
R.to_csv(os.path.join(OUT, 'cv_runs.csv'), index=False); T.to_csv(os.path.join(OUT, 'cv_summary.csv'))
C.to_csv(os.path.join(OUT, 'cv_paired.csv')); P.to_csv(os.path.join(OUT, 'cv_oof_patient_dice.csv')); S.to_csv(os.path.join(OUT, 'cv_subtype.csv'))
