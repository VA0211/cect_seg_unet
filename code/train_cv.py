"""Epoch-based training for revision 2 (patient-level 5-fold CV with a fixed lockbox test set).

Changes from train_2D.py (revision 1), following the reviewers and the supervisors:
  - epochs instead of 6,000 iterations; LR schedule over the planned number of epochs (warmup + cosine or poly)
  - early stopping on the validation Dice (patience, minimum number of epochs), best checkpoint kept
  - validation once per epoch, batched on the GPU (Dice only; HD95 is computed by test_cv.py)
  - mixed precision (AMP), larger batch, data cached in RAM, flips (+ optional affine) done on the GPU
  - full log per epoch (history.csv) for every model; resumable across Kaggle sessions (last.pth)

Example (fold 0, ResNet-50 UNet3+ with CBAM and ASPP):
  python train_cv.py --data_root /kaggle/input/.../npy_dataset --split_csv splits/cv5_lockbox.csv --fold 0 \
      --arch unet3plus --encoder resnet50 --decoder_attn cbam --aspp 1 --out_dir /kaggle/working/runs/r50_cbam_aspp_f0
"""
import argparse
import json
import logging
import math
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataloaders.cv_dataset import CVSliceDataset, WithNegatives
import networks.cv_models as cvm
from networks.cv_models import build_model
from utils.losses import DiceLoss

p = argparse.ArgumentParser()
# data
p.add_argument('--data_root', required=True)
p.add_argument('--split_csv', default='splits/cv5_lockbox.csv')
p.add_argument('--fold', type=int, default=0)
p.add_argument('--phase', default='all', help="all, or a comma list such as 'C2' (portal venous only)")
p.add_argument('--cache', type=int, default=1)
p.add_argument('--neg_frac', type=float, default=0.0, help='share of tumour-free liver slices in every epoch (ablation)')
p.add_argument('--neg_root', default='', help='folder with neg_images.npy and neg_index.csv (needed if neg_frac > 0)')
p.add_argument('--workers', type=int, default=4)
# model
p.add_argument('--arch', default='unet3plus', help='unet3plus | unet | vanilla_unet')
p.add_argument('--encoder', default='resnet50', help='resnet50 | efficientnet_b3 | swin_tiny | swinv2_tiny | '
                                                    'mambavision_t | convnext_tiny')
p.add_argument('--decoder_attn', default='none', help='none | se | cbam')
p.add_argument('--aspp', type=int, default=0)
p.add_argument('--pretrained', type=int, default=1)
p.add_argument('--num_classes', type=int, default=2)
# optimisation
p.add_argument('--epochs', type=int, default=24, help='maximum number of epochs (also the length of the LR schedule)')
p.add_argument('--min_epochs', type=int, default=8)
p.add_argument('--patience', type=int, default=6)
p.add_argument('--batch_size', type=int, default=16)
p.add_argument('--optimizer', default='adamw', help='adamw | sgd')
p.add_argument('--lr', type=float, default=3e-4)
p.add_argument('--weight_decay', type=float, default=1e-4)
p.add_argument('--warmup_epochs', type=float, default=1.0)
p.add_argument('--schedule', default='cosine', help='cosine | poly')
p.add_argument('--amp', type=int, default=1)
p.add_argument('--aug', default='affine', help='flip (as revision 1) | affine (flips + rotation/scale + intensity)')
p.add_argument('--select', default='patient_dice', help='validation metric for checkpoint/early stopping: '
                                                         'patient_dice (mean over patients) | slice_dice')
p.add_argument('--seed', type=int, default=1337)
p.add_argument('--data_parallel', type=int, default=1, help='use all visible GPUs (Kaggle 2 x T4)')
p.add_argument('--bn_groups', type=int, default=2,
               help='on one GPU, run each training batch in this many parts so that BatchNorm sees the same number of '
                    'slices as on Kaggle (2 x T4 with DataParallel: 8 slices per GPU)')
# bookkeeping
p.add_argument('--out_dir', required=True)
p.add_argument('--resume', default='auto', help="auto (out_dir/last.pth if present) | path | ''")
p.add_argument('--time_limit_h', type=float, default=11.4, help='stop cleanly before the Kaggle 12 h limit')
p.add_argument('--samples_per_epoch', type=int, default=8000,
               help='>0: an epoch is this many randomly drawn training slices (new draw every epoch), so that\n'
                    'validation, checkpointing and early stopping happen more often; 0 = all training slices')
p.add_argument('--val_stride', type=int, default=4, help='validate on every k-th validation slice (k=1: all)')
p.add_argument('--channels_last', type=int, default=1)
p.add_argument('--up_fp32', type=int, default=0, help='1: bilinear upsampling in float32 (faster backward on T4)')
p.add_argument('--max_iters_per_epoch', type=int, default=0, help='>0: smoke test with a few iterations')
p.add_argument('--max_val_batches', type=int, default=0, help='>0: smoke test with a few validation batches')
p.add_argument('--device', default='cuda')
args = p.parse_args()

T0 = time.time()
cvm.UPSAMPLE_FP32 = bool(args.up_fp32)
os.makedirs(args.out_dir, exist_ok=True)
logging.basicConfig(filename=os.path.join(args.out_dir, 'log.txt'), level=logging.INFO, force=True,
                    format='[%(asctime)s] %(message)s', datefmt='%m-%d %H:%M:%S')
logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
log = logging.info

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
torch.backends.cudnn.benchmark = True
dev = torch.device(args.device)
if dev.type != 'cuda':
    args.amp, args.data_parallel = 0, 0

# ------------------------------------------------------------------ data
t = time.time()
db_train = CVSliceDataset(args.data_root, args.split_csv, 'train', args.fold, args.phase, bool(args.cache))
db_val = CVSliceDataset(args.data_root, args.split_csv, 'val', args.fold, args.phase, bool(args.cache))
assert not set(db_train.patient) & set(db_val.patient), 'patient overlap between train and val'
log(f'args {vars(args)}')
log(f'[TRAIN] {db_train.n_patients} patients, {len(db_train)} slices | [VAL] {db_val.n_patients} patients, '
    f'{len(db_val)} slices | loaded in {time.time() - t:.0f} s')
db_neg_val = None
if args.neg_frac > 0:
    assert 0 < args.neg_frac < 1 and args.neg_root and args.samples_per_epoch, 'neg_frac needs neg_root and samples_per_epoch'
    db_train = WithNegatives(db_train, args.neg_root, args.phase)
    db_neg_val = WithNegatives(db_val, args.neg_root, args.phase)
    assert not set(db_train.patient) & set(db_val.patient) and not set(db_neg_val.patient) & set(db_train.base.patient)
    log(f'[NEGATIVES] train {db_train.n_neg}, val {db_neg_val.n_neg} tumour-free slices, {args.neg_frac:.0%} of every epoch')


class MixedSampler(torch.utils.data.Sampler):
    """A new draw at every epoch: n slices in total, a fixed share of them tumour-free."""
    def __init__(self, n_pos, n_neg, n, frac):
        self.n_pos, self.n_neg, self.k_neg = n_pos, n_neg, round(n * frac)
        self.k_pos = n - self.k_neg
        assert self.k_neg <= n_neg and self.k_pos <= n_pos, 'not enough slices for one epoch'

    def __iter__(self):
        i = torch.cat([torch.randperm(self.n_pos)[:self.k_pos], self.n_pos + torch.randperm(self.n_neg)[:self.k_neg]])
        return iter(i[torch.randperm(len(i))].tolist())

    def __len__(self):
        return self.k_pos + self.k_neg


class EpochSampler(torch.utils.data.Sampler):
    """A new random draw of n training slices (without replacement) at every epoch."""
    def __init__(self, n_total, n):
        self.n_total, self.n = n_total, min(n, n_total) if n else n_total

    def __iter__(self):
        return iter(torch.randperm(self.n_total)[:self.n].tolist())

    def __len__(self):
        return self.n


sampler = (MixedSampler(db_train.n_pos, db_train.n_neg, args.samples_per_epoch, args.neg_frac) if args.neg_frac > 0
           else EpochSampler(len(db_train), args.samples_per_epoch))
train_loader = DataLoader(db_train, batch_size=args.batch_size, sampler=sampler,
                          drop_last=True,
                          num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
val_loader = DataLoader(torch.utils.data.Subset(db_val, range(0, len(db_val), args.val_stride)), batch_size=args.batch_size * 2, shuffle=False,
                        num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
val_patient = np.array(db_val.patient)

# ------------------------------------------------------------------ model
model = build_model(args.arch, args.encoder, args.num_classes,
                    None if args.decoder_attn == 'none' else args.decoder_attn, bool(args.aspp),
                    bool(args.pretrained)).to(dev)
MF = torch.channels_last if args.channels_last and dev.type == 'cuda' else torch.contiguous_format
model = model.to(memory_format=MF)
n_params = sum(q.numel() for q in model.parameters())
log(f'model {args.arch}/{args.encoder} attn={args.decoder_attn} aspp={args.aspp}: {n_params / 1e6:.2f} M parameters')


class SplitBatch(nn.Module):
    """One-GPU equivalent of DataParallel over n GPUs for BatchNorm: every part of the batch is normalised with its
    own statistics, and only the first part updates the running statistics (DataParallel keeps those of GPU 0)."""
    def __init__(self, module, n):
        super().__init__()
        self.module, self.n = module, n
        self.bns = [m for m in module.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]

    def forward(self, x):
        if not self.training or self.n < 2:
            return self.module(x)
        parts = x.chunk(self.n)
        out = [self.module(parts[0])]
        momentum = [m.momentum for m in self.bns]
        for m in self.bns:
            m.momentum = 0.0
        try:
            out += [self.module(q) for q in parts[1:]]
        finally:
            for m, v in zip(self.bns, momentum):
                m.momentum = v
        return torch.cat(out)


n_gpu = torch.cuda.device_count() if dev.type == 'cuda' and args.data_parallel else 1
assert n_gpu <= 2, 'more than 2 GPUs visible: use run_queue.py, or set CUDA_VISIBLE_DEVICES to a single GPU'
net = nn.DataParallel(model) if n_gpu > 1 else SplitBatch(model, args.bn_groups)
if dev.type == 'cuda':
    log(f'GPUs used: {n_gpu} ({torch.cuda.get_device_name(0)}), BatchNorm groups per batch: '
        f'{n_gpu if n_gpu > 1 else args.bn_groups} | torch {torch.__version__}')

if args.optimizer == 'sgd':
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
else:
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
scaler = torch.amp.GradScaler(dev.type, enabled=bool(args.amp))
ce_loss, dice_loss = nn.CrossEntropyLoss(), DiceLoss(args.num_classes)

iters_per_epoch = len(train_loader) if not args.max_iters_per_epoch else min(len(train_loader),
                                                                              args.max_iters_per_epoch)
total_iters = args.epochs * iters_per_epoch
warmup_iters = int(args.warmup_epochs * iters_per_epoch)


def lr_at(it):
    if it < warmup_iters:
        return args.lr * (it + 1) / warmup_iters
    r = (it - warmup_iters) / max(1, total_iters - warmup_iters)
    if args.schedule == 'poly':
        return args.lr * (1 - r) ** 0.9
    return args.lr * 0.5 * (1 + math.cos(math.pi * r))


def augment(x, y):
    """x: [B,1,H,W] float, y: [B,H,W] long, on the GPU."""
    B = x.shape[0]
    m = torch.rand(B, device=x.device) < 0.5
    x = torch.where(m[:, None, None, None], x.flip(-1), x)
    y = torch.where(m[:, None, None], y.flip(-1), y)
    m = torch.rand(B, device=x.device) < 0.5
    x = torch.where(m[:, None, None, None], x.flip(-2), x)
    y = torch.where(m[:, None, None], y.flip(-2), y)
    if args.aug == 'affine':
        ang = (torch.rand(B, device=x.device) * 2 - 1) * math.radians(15)
        sc = 1 + (torch.rand(B, device=x.device) * 2 - 1) * 0.15
        cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
        theta = torch.stack([torch.stack([cos, -sin, torch.zeros_like(cos)], 1),
                             torch.stack([sin, cos, torch.zeros_like(cos)], 1)], 1)
        apply = (torch.rand(B, device=x.device) < 0.5)[:, None, None]
        eye = torch.eye(2, 3, device=x.device).expand(B, 2, 3)
        theta = torch.where(apply, theta, eye)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, mode='bilinear', padding_mode='border', align_corners=False)
        y = F.grid_sample(y[:, None].float(), grid, mode='nearest', padding_mode='zeros',
                          align_corners=False)[:, 0].long()
        # intensity: contrast and brightness on the normalised CT values
        x = x * (1 + (torch.rand(B, 1, 1, 1, device=x.device) * 2 - 1) * 0.1) \
            + (torch.rand(B, 1, 1, 1, device=x.device) * 2 - 1) * 0.1
    return x, y


@torch.no_grad()
def validate():
    net.eval()
    dice = np.zeros(len(db_val), np.float32)
    empty = np.zeros(len(db_val), bool)
    seen = np.zeros(len(db_val), bool)
    loss_sum, n = 0.0, 0
    for vb, b in enumerate(val_loader):
        if args.max_val_batches and vb >= args.max_val_batches:
            break
        x, y, idx = b['image'].to(dev, non_blocking=True), b['label'].to(dev, non_blocking=True), b['idx'].numpy()
        x = x.contiguous(memory_format=MF)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=bool(args.amp)):
            out = net(x)
        out = out.float()
        loss_sum += (0.5 * (ce_loss(out, y) + dice_loss(torch.softmax(out, 1), y[:, None]))).item() * len(x)
        n += len(x)
        pred = out.argmax(1) == 1
        gt = y == 1
        inter = (pred & gt).sum((1, 2)).float()
        s = pred.sum((1, 2)).float() + gt.sum((1, 2)).float()
        d = torch.where(s > 0, 2 * inter / s.clamp(min=1), torch.ones_like(s))
        dice[idx] = d.cpu().numpy()
        seen[idx] = True
        empty[idx] = (pred.sum((1, 2)) == 0).cpu().numpy()
    net.train()
    dice, empty = dice[seen], empty[seen]  # all slices, except in a smoke test with --max_val_batches
    patient_dice = pd.Series(dice).groupby(val_patient[seen]).mean().mean()
    return dict(val_loss=loss_sum / n, val_slice_dice=float(dice.mean()), val_patient_dice=float(patient_dice),
                val_empty_pct=float(100 * empty.mean()))


@torch.no_grad()
def negative_fp_rate():
    """Share of the tumour-free validation slices that get a prediction (logged only, not used for selection)."""
    net.eval()
    x = db_neg_val.images[::args.val_stride]
    hit = 0
    for i in range(0, len(x), args.batch_size * 2):
        b = torch.from_numpy(x[i:i + args.batch_size * 2].astype(np.float32))[:, None].to(dev).contiguous(memory_format=MF)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=bool(args.amp)):
            out = net(b)
        hit += (out.argmax(1) == 1).flatten(1).any(1).sum().item()
    net.train()
    return 100 * hit / max(len(x), 1)


# ------------------------------------------------------------------ resume
start_epoch, best, best_epoch, bad, history = 0, -1.0, -1, 0, []
ckpt_path = os.path.join(args.out_dir, 'last.pth')
resume = ckpt_path if args.resume == 'auto' and os.path.exists(ckpt_path) else (
    args.resume if args.resume not in ('auto', '') else '')
if resume:
    ck = torch.load(resume, map_location=dev, weights_only=False)
    model.load_state_dict(ck['model'])
    opt.load_state_dict(ck['opt'])
    scaler.load_state_dict(ck['scaler'])
    start_epoch, best, best_epoch, bad, history = ck['epoch'] + 1, ck['best'], ck['best_epoch'], ck['bad'], ck['history']
    if 'best_model' in ck and not os.path.exists(os.path.join(args.out_dir, 'best.pth')):
        torch.save(ck['best_model'], os.path.join(args.out_dir, 'best.pth'))
    torch.manual_seed(args.seed + start_epoch)  # do not repeat the random draws of the first epochs
    torch.cuda.manual_seed_all(args.seed + start_epoch)
    log(f'resumed from {resume} at epoch {start_epoch} (best {best:.4f} at epoch {best_epoch})')

# ------------------------------------------------------------------ train
status = 'max_epochs'
epoch_time = None
for epoch in range(start_epoch, args.epochs):
    if epoch_time and (time.time() - T0 + 1.15 * epoch_time) / 3600 > args.time_limit_h:
        status = 'time_limit'
        # keep the best weights inside last.pth: a new Kaggle session starts with an empty output folder
        ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        ck['best_model'] = torch.load(os.path.join(args.out_dir, 'best.pth'), map_location='cpu')
        torch.save(ck, ckpt_path)
        log(f'stopping before epoch {epoch}: time limit ({args.time_limit_h} h). Resume in a new session with '
            f'--resume <previous out_dir>/last.pth')
        break
    te = time.time()
    net.train()
    tl, tn = 0.0, 0
    for k, b in enumerate(train_loader):
        if k >= iters_per_epoch:
            break
        it = epoch * iters_per_epoch + k
        for g in opt.param_groups:
            g['lr'] = lr_at(it)
        x, y = b['image'].to(dev, non_blocking=True), b['label'].to(dev, non_blocking=True)
        x, y = augment(x, y)
        x = x.contiguous(memory_format=MF)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=bool(args.amp)):
            out = net(x)
        out = out.float()
        loss = 0.5 * (ce_loss(out, y) + dice_loss(torch.softmax(out, 1), y[:, None]))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        tl += loss.item()
        tn += 1
    train_time = time.time() - te
    v = validate()
    if db_neg_val is not None:
        v['val_neg_fp_pct'] = negative_fp_rate()
    epoch_time = time.time() - te
    score = v['val_patient_dice'] if args.select == 'patient_dice' else v['val_slice_dice']
    improved = score > best
    if improved:
        best, best_epoch, bad = score, epoch, 0
        torch.save(model.state_dict(), os.path.join(args.out_dir, 'best.pth'))
    else:
        bad += 1
    row = dict(epoch=epoch, lr=opt.param_groups[0]['lr'], train_loss=tl / max(tn, 1), **v,
               train_min=train_time / 60, epoch_min=epoch_time / 60, best=improved)
    history.append(row)
    pd.DataFrame(history).to_csv(os.path.join(args.out_dir, 'history.csv'), index=False)
    log(f"epoch {epoch:3d} lr {row['lr']:.2e} train_loss {row['train_loss']:.4f} val_loss {v['val_loss']:.4f} "
        f"val_dice slice {v['val_slice_dice']:.4f} patient {v['val_patient_dice']:.4f} empty {v['val_empty_pct']:.1f}% "
        + (f"neg FP {v['val_neg_fp_pct']:.1f}% " if db_neg_val is not None else '') +
        f"| {epoch_time / 60:.1f} min{' *best*' if improved else ''}")
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), epoch=epoch,
                    best=best, best_epoch=best_epoch, bad=bad, history=history, args=vars(args)), ckpt_path)
    if epoch + 1 >= args.min_epochs and bad >= args.patience:
        status = 'early_stopping'
        log(f'early stopping at epoch {epoch}: no improvement for {bad} epochs')
        break

summary = dict(status=status, best_epoch=best_epoch, best_val=best, select=args.select,
               epochs_run=len(history), params_M=n_params / 1e6, hours=(time.time() - T0) / 3600,
               iters_per_epoch=iters_per_epoch, train_slices=len(db_train), val_slices=len(db_val), args=vars(args))
json.dump(summary, open(os.path.join(args.out_dir, 'summary.json'), 'w'), indent=1)
log(f'{status}: best {args.select} {best:.4f} at epoch {best_epoch}')
if status != 'time_limit' and os.path.exists(ckpt_path):
    os.remove(ckpt_path)  # only best.pth is kept once training has finished (saves Kaggle output space)
