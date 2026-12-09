"""Patient-level split for revision 2: a fixed lockbox test set (20%) and 5-fold cross-validation on the rest.

Every patient (all phases and slices) belongs to exactly one role:
  role = test  -> lockbox, never used for training or model selection
  role = dev   -> fold 0..4; in run k, fold k is the validation set (checkpoint selection, early stopping)
                  and the other four folds are the training set
Both steps are stratified by tumour subtype (HCC / ICC / cHCC-CCA).

Usage: python make_cv_splits.py --data_root <npy_dataset> --subtypes <csv with patient_id,tumor_type> \
                                --out splits/cv5_lockbox.csv
The npy file names are {oldsplit}_{patient}_{phase}_{slice}.npy; the old split prefix is ignored.
"""
import argparse
import os
from collections import Counter

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

p = argparse.ArgumentParser()
p.add_argument('--data_root', required=True)
p.add_argument('--subtypes', required=True)
p.add_argument('--out', default='splits/cv5_lockbox.csv')
p.add_argument('--test_frac', type=float, default=0.2)
p.add_argument('--folds', type=int, default=5)
p.add_argument('--seed', type=int, default=2026)
p.add_argument('--search', type=int, default=500, help='number of seeds tried for balanced slice counts')
a = p.parse_args()

files = sorted(os.listdir(os.path.join(a.data_root, 'images')))
n_slices = Counter(f.split('_')[1] for f in files)
phases = {}
for f in files:
    phases.setdefault(f.split('_')[1], set()).add(f.split('_')[2])

sub = pd.read_csv(a.subtypes).set_index('patient_id').tumor_type
df = pd.DataFrame({'patient_id': sorted(n_slices)})
df['tumor_type'] = df.patient_id.map(sub)
assert df.tumor_type.notna().all(), 'subtype missing for %s' % df[df.tumor_type.isna()].patient_id.tolist()
df['n_slices'] = df.patient_id.map(n_slices)
df['phases'] = df.patient_id.map(lambda q: ','.join(sorted(phases[q], key=['P', 'C1', 'C2', 'C3'].index)))



def assign(seed):
    dev, test = train_test_split(df.patient_id, test_size=a.test_frac, stratify=df.tumor_type, random_state=seed)
    role = pd.Series('dev', index=df.index)
    role[df.patient_id.isin(test)] = 'test'
    fold = pd.Series(-1, index=df.index)
    d = df[role == 'dev']
    skf = StratifiedKFold(n_splits=a.folds, shuffle=True, random_state=seed)
    for k, (_, idx) in enumerate(skf.split(d.patient_id, d.tumor_type)):
        fold[d.index[idx]] = k
    return role, fold


def imbalance(role, fold):
    """Relative spread of slice counts: across the folds, and of the test share around test_frac."""
    s = df.n_slices.groupby(fold[role == 'dev']).sum()
    t = df.n_slices[role == 'test'].sum() / df.n_slices.sum()
    return (s.max() - s.min()) / s.mean() + abs(t - a.test_frac) / a.test_frac


# The seed is chosen only from slice counts (no outcome information): among a.search seeds, keep the one whose
# folds and test set have the most even numbers of slices.
seeds = range(a.seed, a.seed + a.search)
best = min(seeds, key=lambda sd: imbalance(*assign(sd)))
df['role'], df['fold'] = assign(best)
print('seed', best, 'imbalance', round(imbalance(df.role, df.fold), 3))

os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
df.to_csv(a.out, index=False)

df['group'] = df.apply(lambda r: 'test' if r.role == 'test' else f'fold{r.fold}', axis=1)
summ = df.groupby('group').agg(patients=('patient_id', 'size'), slices=('n_slices', 'sum'))
summ = summ.join(pd.crosstab(df.group, df.tumor_type))
print(summ.to_string())
print('total', len(df), 'patients,', df.n_slices.sum(), 'slices')
