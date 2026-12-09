"""Parameters, GFLOPs (one 1 x 256 x 256 slice) and GPU inference time of a revision-2 model.

python model_complexity.py --arch unet3plus --encoder resnet50 --decoder_attn cbam --aspp 1 --out complexity.json
GFLOPs are counted with fvcore (one multiply-add = one FLOP, the usual convention in segmentation papers).
"""
import argparse
import json
import time

import torch

from networks.cv_models import build_model

p = argparse.ArgumentParser()
p.add_argument('--arch', default='unet3plus')
p.add_argument('--encoder', default='resnet50')
p.add_argument('--decoder_attn', default='none')
p.add_argument('--aspp', type=int, default=0)
p.add_argument('--img_size', type=int, default=256)
p.add_argument('--batch_size', type=int, default=32)
p.add_argument('--out', default='complexity.json')
a, _ = p.parse_known_args()

dev = torch.device('cuda')
m = build_model(a.arch, a.encoder, 2, None if a.decoder_attn == 'none' else a.decoder_attn, bool(a.aspp),
                pretrained=False).to(dev).eval()
r = dict(arch=a.arch, encoder=a.encoder, decoder_attn=a.decoder_attn, aspp=a.aspp,
         params_M=sum(q.numel() for q in m.parameters()) / 1e6)
x1 = torch.randn(1, 1, a.img_size, a.img_size, device=dev)
try:
    from fvcore.nn import FlopCountAnalysis
    fl = FlopCountAnalysis(m, x1)
    fl.unsupported_ops_warnings(False)
    fl.uncalled_modules_warnings(False)
    r['GFLOPs'] = fl.total() / 1e9
except Exception as e:  # e.g. custom CUDA kernels of Mamba
    r['GFLOPs'] = None
    r['GFLOPs_error'] = str(e)[:200]

with torch.no_grad():
    for bs, key in [(1, 'ms_per_slice_bs1'), (a.batch_size, f'ms_per_slice_bs{a.batch_size}')]:
        x = torch.randn(bs, 1, a.img_size, a.img_size, device=dev)
        with torch.autocast('cuda', dtype=torch.float16):
            for _ in range(10):
                m(x)
            torch.cuda.synchronize()
            t = time.time()
            n = 50 if bs == 1 else 10
            for _ in range(n):
                m(x)
            torch.cuda.synchronize()
        r[key] = 1000 * (time.time() - t) / (n * bs)
r['gpu'] = torch.cuda.get_device_name(0)
print(json.dumps(r, indent=1))
json.dump(r, open(a.out, 'w'), indent=1)
