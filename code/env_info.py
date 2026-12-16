"""Print library versions and GPUs, test one GPU computation, and print the setup_server.sh command that reproduces
these versions. Run it on Kaggle first, then on the server, and compare."""
import platform
from importlib.metadata import PackageNotFoundError, version

import torch

PKG = ['torch', 'torchvision', 'timm', 'transformers', 'numpy', 'scipy', 'pandas', 'medpy']
v = {'python': platform.python_version()}
for k in PKG:
    try:
        v[k] = version(k)
    except PackageNotFoundError:
        v[k] = None
v['torch'] = torch.__version__            # keeps the +cuXXX suffix
for k, x in v.items():
    print(f'{k:<13}{x}')
print('cuda', torch.version.cuda, '| GPUs:', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
for i in range(torch.cuda.device_count()):
    x = torch.randn(2, 8, 64, 64, device=f'cuda:{i}')
    with torch.autocast('cuda', dtype=torch.float16):
        torch.nn.Conv2d(8, 8, 3).to(x.device)(x).sum().item()
    print(f'GPU {i}: computation ok')
if not torch.cuda.is_available():
    print('WARNING: torch cannot see a GPU')
py = '.'.join(v['python'].split('.')[:2])
print('\nSETUP COMMAND:\nPY=%s ' % py + ' '.join(f"{k.upper()}={v[k].split('+')[0] if k != 'torch' else v[k]}"
                                                for k in PKG if v[k]) + ' bash setup_server.sh')
