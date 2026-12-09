"""Patient-level slice dataset for revision 2 (fixed lockbox test set + 5-fold CV, see make_cv_splits.py).

The npy files ({oldsplit}_{patient}_{phase}_{slice}.npy, 256 x 256, float16 image / uint8 mask) are selected by
patient ID through the split CSV; the old split prefix of the file names is ignored.
Augmentation is done on the GPU in train_cv.py, so this dataset only loads arrays.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def subset_patients(split_csv, subset, fold):
    """subset: train | val | test | dev (all non-test patients). fold k: validation fold of run k."""
    s = pd.read_csv(split_csv)
    if subset == 'test':
        q = s.role == 'test'
    elif subset == 'dev':
        q = s.role == 'dev'
    elif subset == 'val':
        q = (s.role == 'dev') & (s.fold == fold)
    elif subset == 'train':
        q = (s.role == 'dev') & (s.fold != fold)
    else:
        raise ValueError(subset)
    return set(s.patient_id[q])


class CVSliceDataset(Dataset):
    def __init__(self, data_root, split_csv, subset, fold=0, phase=None, cache=True, workers=16):
        self.img_dir = os.path.join(data_root, 'images')
        self.msk_dir = os.path.join(data_root, 'masks')
        pts = subset_patients(split_csv, subset, fold)
        phases = None if phase in (None, '', 'all') else set(phase.split(','))
        self.files = []
        for f in sorted(os.listdir(self.img_dir)):
            parts = f[:-4].split('_')
            if len(parts) >= 4 and parts[1] in pts and (phases is None or parts[2] in phases):
                self.files.append(f)
        self.patient = [f.split('_')[1] for f in self.files]
        self.phase = [f.split('_')[2] for f in self.files]
        self.n_patients = len(set(self.patient))
        self.images = self.masks = None
        if cache:
            # ~128 kB image + 64 kB mask per slice: about 6 GB for a training fold
            with ThreadPoolExecutor(workers) as ex:
                pairs = list(ex.map(self._read, self.files))
            self.images = np.stack([p[0] for p in pairs])
            self.masks = np.stack([p[1] for p in pairs])

    def _read(self, f):
        return (np.load(os.path.join(self.img_dir, f)).astype(np.float16),
                np.load(os.path.join(self.msk_dir, f)).astype(np.uint8))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        if self.images is not None:
            img, msk = self.images[i], self.masks[i]
        else:
            img, msk = self._read(self.files[i])
        return {'image': torch.from_numpy(img.astype(np.float32))[None],
                'label': torch.from_numpy(msk.astype(np.int64)),
                'idx': i}
