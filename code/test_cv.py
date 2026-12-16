"""Evaluate revision-2 checkpoints on the lockbox test set (or a validation fold).

One CSV per checkpoint with per-slice metrics, and, when several checkpoints are given (the 5 fold models), also
the ensemble (mean of the softmax probabilities). Predicted masks are saved as packed bits for later analyses
(3D stacking, failure analysis, Grad-CAM selection).

Metric conventions (the same for every table of revision 2):
  Dice, IoU, precision, sensitivity per slice; an empty prediction on a slice with tumour gives Dice = IoU =
  sensitivity = 0 and precision undefined (NaN). HD95 is computed only for non-empty predictions (pixels; the
  conversion to mm is done later with the voxel spacing); empty_pred flags the rest.

Example:
  python test_cv.py --data_root .../npy_dataset --split_csv splits/cv5_lockbox.csv --subset test \
      --arch unet3plus --encoder resnet50 --decoder_attn cbam --aspp 1 \
      --ckpt runs/f0/best.pth runs/f1/best.pth runs/f2/best.pth runs/f3/best.pth runs/f4/best.pth \
      --names f0 f1 f2 f3 f4 --out_dir results/r50_cbam_aspp
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
from medpy import metric
from torch.utils.data import DataLoader

from dataloaders.cv_dataset import CVSliceDataset
from networks.cv_models import build_model

p = argparse.ArgumentParser()
p.add_argument('--data_root', required=True)
p.add_argument('--split_csv', default='splits/cv5_lockbox.csv')
p.add_argument('--subset', default='test', help='test (lockbox) | val (needs --fold)')
p.add_argument('--fold', type=int, default=0)
p.add_argument('--phase', default='all')
p.add_argument('--arch', default='unet3plus')
p.add_argument('--encoder', default='resnet50')
p.add_argument('--decoder_attn', default='none')
p.add_argument('--aspp', type=int, default=0)
p.add_argument('--num_classes', type=int, default=2)
p.add_argument('--ckpt', nargs='+', required=True)
p.add_argument('--names', nargs='+', default=None)
p.add_argument('--batch_size', type=int, default=32)
p.add_argument('--out_dir', required=True)
args, _ = p.parse_known_args()  # training-only options in the shared command line are ignored
names = args.names or [f'model{i}' for i in range(len(args.ckpt))]
os.makedirs(args.out_dir, exist_ok=True)
dev = torch.device('cuda')

db = CVSliceDataset(args.data_root, args.split_csv, args.subset, args.fold, args.phase, cache=True)
loader = DataLoader(db, batch_size=args.batch_size, shuffle=False, num_workers=2)
print(f'[{args.subset.upper()}] {db.n_patients} patients, {len(db)} slices')
gt = db.masks.astype(bool)


@torch.no_grad()
def predict(ckpt):
    model = build_model(args.arch, args.encoder, args.num_classes,
                        None if args.decoder_attn == 'none' else args.decoder_attn, bool(args.aspp),
                        pretrained=False).to(dev)
    model.load_state_dict(torch.load(ckpt, map_location=dev))
    model.eval()
    prob = np.zeros((len(db),) + gt.shape[1:], np.float16)
    for b in loader:
        with torch.autocast('cuda', dtype=torch.float16):
            out = model(b['image'].to(dev))
        prob[b['idx'].numpy()] = torch.softmax(out.float(), 1)[:, 1].cpu().numpy()
    return prob


def slice_metrics(a):
    pr, g = a
    ps, gs = int(pr.sum()), int(g.sum())
    tp = int((pr & g).sum())
    r = dict(gt_px=gs, pred_px=ps, empty_pred=int(ps == 0))
    r['Dice'] = 2 * tp / (ps + gs) if ps + gs else 1.0
    r['IoU'] = tp / (ps + gs - tp) if ps + gs - tp else 1.0
    r['Precision'] = tp / ps if ps else np.nan
    r['Sensitivity'] = tp / gs if gs else np.nan
    r['HD95'] = metric.binary.hd95(pr, g) if ps and gs else np.nan
    return r


def evaluate(pred, name):
    with Pool(min(16, max(1, os.cpu_count() - 1))) as pool:
        rows = pool.map(slice_metrics, zip(pred, gt), chunksize=64)
    df = pd.DataFrame(rows)
    df.insert(0, 'file', db.files)
    df.insert(1, 'patient_id', db.patient)
    df.insert(2, 'phase', db.phase)
    df.to_csv(os.path.join(args.out_dir, f'test_results_{name}.csv'), index=False)
    np.savez_compressed(os.path.join(args.out_dir, f'pred_{name}.npz'), files=np.array(db.files),
                        masks=np.packbits(pred, axis=-1))
    pm = df.groupby('patient_id')[['Dice', 'IoU', 'HD95', 'Precision', 'Sensitivity']].mean()
    print(f"{name:>10}: patient Dice {pm.Dice.mean():.4f} (SD {pm.Dice.std():.4f}) | slice Dice {df.Dice.mean():.4f} | "
          f"IoU {pm.IoU.mean():.4f} | HD95 non-empty {pm.HD95.mean():.2f} px | empty {100 * df.empty_pred.mean():.1f}%")
    return pm.Dice.mean()


summary = {}
ens = None
for ck, name in zip(args.ckpt, names):
    prob = predict(ck)
    summary[name] = evaluate(prob > 0.5, name)
    if len(args.ckpt) > 1:
        ens = prob.astype(np.float32) if ens is None else ens + prob
if ens is not None:
    summary['ensemble'] = evaluate(ens / len(args.ckpt) > 0.5, 'ensemble')
s = pd.Series(summary, name='patient_dice')
s.to_csv(os.path.join(args.out_dir, 'summary_patient_dice.csv'))
folds = s.drop('ensemble', errors='ignore')
if len(folds) > 1:
    print(f'fold models: patient Dice {folds.mean():.4f} +/- {folds.std():.4f} (mean +/- SD over {len(folds)} models)')
