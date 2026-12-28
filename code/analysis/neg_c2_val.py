"""Validation-fold results of the runs trained with tumour-free slices (_neg) and on the portal venous phase only (_C2),
paired by patient with the original models. Checkpoints were picked on the same folds."""
from paths import CODE, SPLIT, ROOT, RUNS, EXTRA, NPY, OUT
import json, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon
R = ROOT; S = EXTRA
rng = np.random.default_rng(1337); ci = lambda x: np.percentile(rng.choice(np.asarray(x), (5000, len(x))).mean(1), [2.5, 97.5])
def cv(run, base=True):
    o = []
    for k in range(5):
        f = next((RUNS / run / f'f{k}/val_eval').glob('test_results_*.csv')) if base else S / f'{run}_f{k}/val_eval/test_results_{run}_f{k}.csv'
        o.append(pd.read_csv(f).assign(fold=k))
    return pd.concat(o, ignore_index=True)
rows = []
for m in ['r50', 'r50_cbam_aspp']:
    a = cv(m)
    for suf, sel in [('_neg', a), ('_C2', a[a.phase == 'C2'].reset_index(drop=True))]:
        b = cv(m + suf, False); assert set(b.file) == set(sel.file), (m, suf, len(b), len(sel))
        A, B = (d.groupby('patient_id').Dice.mean() for d in (sel, b)); x = B - A; lo, hi = ci(x)
        fo = [d.groupby(['fold', 'patient_id']).Dice.mean().groupby('fold').mean() for d in (sel, b)]
        rows.append(dict(run=m + suf, n=len(x), orig=fo[0].mean(), new=fo[1].mean(), new_sd=fo[1].std(), folds_better=int((fo[1] > fo[0]).sum()), diff=x.mean(), lo=lo, hi=hi, better=int((x > 0).sum()), p=wilcoxon(x).pvalue,
                         empty_orig=100 * sel.empty_pred.mean(), empty_new=100 * b.empty_pred.mean(), prec_o=sel.Precision.mean(), prec_n=b.Precision.mean()))
T = pd.DataFrame(rows); print(T.round(4).T.to_string()); T.to_csv(OUT / 'neg_c2_val.csv', index=False)
h = pd.read_csv(S / 'r50_neg_f0/history.csv'); print(list(h.columns))
for m in ['r50_neg', 'r50_cbam_aspp_neg']:
    for k in range(5):
        h = pd.read_csv(S / f'{m}_f{k}/history.csv'); b = h.loc[h.val_patient_dice.idxmax()]; s = json.load(open(S / f'{m}_f{k}/summary.json'))
        c = [c for c in h if 'neg' in c.lower()]; print(m, k, 'epochs', len(h), 'best', int(b.epoch), s['status'], round(b.val_patient_dice, 3), {q: round(float(b[q]), 3) for q in c}, 'nan', int(h[['val_patient_dice']].isna().sum().sum()))
