"""Quick speed check on Kaggle (about 5 to 10 minutes): which settings make training fastest?

Model throughput is measured on random tensors (no data loading), then the data loader alone.
python bench_speed.py --data_root <npy_dataset> --arch unet3plus --encoder resnet50
"""
import argparse
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import networks.cv_models as cvm
from dataloaders.cv_dataset import CVSliceDataset
from utils.losses import DiceLoss

p = argparse.ArgumentParser()
p.add_argument('--data_root', default='')
p.add_argument('--split_csv', default='splits/cv5_lockbox.csv')
p.add_argument('--arch', default='unet3plus')
p.add_argument('--encoder', default='resnet50')
p.add_argument('--decoder_attn', default='none')
p.add_argument('--aspp', type=int, default=0)
p.add_argument('--batch_size', type=int, default=16)
p.add_argument('--iters', type=int, default=20)
a, _ = p.parse_known_args()
dev = torch.device('cuda')
torch.backends.cudnn.benchmark = True
ce, dl = nn.CrossEntropyLoss(), DiceLoss(2)


def run(amp, up_fp32, channels_last, dp):
    cvm.UPSAMPLE_FP32 = up_fp32
    mf = torch.channels_last if channels_last else torch.contiguous_format
    m = cvm.build_model(a.arch, a.encoder, 2, None if a.decoder_attn == 'none' else a.decoder_attn, bool(a.aspp),
                        pretrained=False).to(dev).to(memory_format=mf)
    net = nn.DataParallel(m) if dp else m
    opt = torch.optim.AdamW(m.parameters(), 1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    x = torch.randn(a.batch_size, 1, 256, 256, device=dev).contiguous(memory_format=mf)
    y = (torch.rand(a.batch_size, 256, 256, device=dev) > 0.9).long()

    def step():
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            out = net(x)
        out = out.float()
        loss = 0.5 * (ce(out, y) + dl(torch.softmax(out, 1), y[:, None]))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    for _ in range(5):
        step()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(a.iters):
        step()
    torch.cuda.synchronize()
    train = a.iters * a.batch_size / (time.time() - t)
    net.eval()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=amp):
        xb = torch.randn(2 * a.batch_size, 1, 256, 256, device=dev).contiguous(memory_format=mf)
        for _ in range(3):
            net(xb)
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(a.iters):
            net(xb)
        torch.cuda.synchronize()
    infer = a.iters * 2 * a.batch_size / (time.time() - t)
    del m, net, opt
    torch.cuda.empty_cache()
    return train, infer


print(f'{a.arch}/{a.encoder} attn={a.decoder_attn} aspp={a.aspp}, batch {a.batch_size}, '
      f'{torch.cuda.device_count()} x {torch.cuda.get_device_name(0)}')
print(f"{'setting':<44}{'train img/s':>12}{'infer img/s':>12}")
settings = [('fp32, 1 GPU', False, False, False, False),
            ('AMP, 1 GPU (as the 10 h run, 1 GPU)', True, False, False, False),
            ('AMP + fp32 upsampling, 1 GPU', True, True, False, False),
            ('AMP + fp32 upsampling + channels-last, 1 GPU', True, True, True, False)]
if torch.cuda.device_count() > 1:
    settings += [('AMP, 2 GPUs DataParallel (as the 10 h run)', True, False, False, True),
                 ('AMP + fp32 upsampling, 2 GPUs', True, True, False, True),
                 ('AMP + fp32 upsampling + channels-last, 2 GPUs', True, True, True, True)]
for name, *cfg in settings:
    try:
        tr, inf = run(*cfg)
        print(f'{name:<44}{tr:>12.1f}{inf:>12.1f}', flush=True)
    except Exception as e:
        print(f'{name:<44} failed: {str(e)[:120]}', flush=True)

if a.data_root:
    t = time.time()
    db = CVSliceDataset(a.data_root, a.split_csv, 'val', 0, cache=True)
    print(f'cache of {len(db)} slices loaded in {time.time() - t:.0f} s')
    for w in [2, 4]:
        dl_ = DataLoader(db, batch_size=a.batch_size, shuffle=True, num_workers=w, pin_memory=True, drop_last=True)
        t, n = time.time(), 0
        for k, b in enumerate(dl_):
            b['image'].to(dev, non_blocking=True)
            n += len(b['image'])
            if k == 150:
                break
        print(f'data loader, {w} workers: {n / (time.time() - t):.0f} img/s')
