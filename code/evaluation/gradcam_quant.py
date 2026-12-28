"""Revision 2: quantitative Grad-CAM on the lockbox test set (patient-level fold models, UNet3+ decoder).

For each model and each of its 5 fold models, Grad-CAM is computed at two layers:
  bottleneck = deepest encoder feature after reduction (and ASPP, when present): head.aspp
  decoder    = last decoder stage before the output convolution:              head.fuse['1']
Target score: sum of the tumour logits over the predicted tumour pixels (all pixels if the prediction is empty).

Metrics per slice (CAM upsampled to 256 x 256, ReLU, scaled to [0, 1]):
  epg        energy-based pointing game: share of the CAM energy inside the ground-truth tumour
  epg_ratio  epg divided by the tumour's share of the image (1 = no better than uniform)
  pg         pointing game: CAM maximum inside the tumour dilated by 3 px
  del_top_k / del_rand_k  relative drop of the target score after setting the top-k% CAM pixels (or k% random
             pixels inside the image) to 0 (= mean intensity after z-score), k = 5, 10, 20
  stab_cos   cosine similarity between the CAM of the image and of the image + Gaussian noise (sigma 0.1)
Deletion and stability are computed on a fixed random subset of slices (--n_sub) to save time.
Each slice also carries its ensemble test Dice group (success Dice >= 0.5, partial, failure Dice < 0.2, empty).

Outputs: gradcam_slices.csv (one row per model x fold x layer x slice), gradcam_summary.csv, examples_*.npz
"""
import argparse, glob, json, os, re, sys, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from scipy.ndimage import binary_dilation

p = argparse.ArgumentParser()
p.add_argument('--code', default='/kaggle/working/cect_seg_unet/code')
p.add_argument('--inputs', default='/kaggle/input')
p.add_argument('--test_results', default='', help='folder with <model>/test_results_ensemble.csv (optional, for Dice groups)')
p.add_argument('--out_dir', default='/kaggle/working/gradcam')
p.add_argument('--models', default='r50,r50_cbam,r50_cbam_aspp')
p.add_argument('--n_sub', type=int, default=1000)
p.add_argument('--batch', type=int, default=8)
p.add_argument('--shard', default='0/1', help='i/n: every n-th model-fold (one process per GPU)')
p.add_argument('--deadline', type=float, default=0, help='unix time; start no new model-fold after it')
p.add_argument('--merge', action='store_true', help='merge the saved parts and print the tables')
p.add_argument('--limit', type=int, default=0)
a = p.parse_args()
sys.path.insert(0, a.code)
from networks.cv_models import build_model
from dataloaders.cv_dataset import CVSliceDataset
os.makedirs(a.out_dir, exist_ok=True)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(0); rng = np.random.default_rng(0)

root = os.path.dirname(sorted(glob.glob(os.path.join(a.inputs, '**', 'npy_dataset', 'images'), recursive=True))[0])
db = CVSliceDataset(root, os.path.join(a.code, 'splits', 'cv5_lockbox.csv'), 'test', cache=True)
N = len(db) if not a.limit else a.limit
gt = db.masks[:N].astype(bool)
sub = np.sort(rng.choice(N, min(a.n_sub, N), replace=False)); in_sub = np.isin(np.arange(N), sub)
print(f'test slices {N}, subset for deletion/stability {len(sub)}')

runs = {}
for f in glob.glob(os.path.join(a.inputs, '**', 'best.pth'), recursive=True):
    m = re.match(r'(.+)_f([0-4])$', os.path.basename(os.path.dirname(f)))
    if m: runs.setdefault(m[1], {})[int(m[2])] = f

class CAM:
    def __init__(self, layer):
        self.h1 = layer.register_forward_hook(self.hook)
    def hook(self, m, i, o):   # the graph starts at this activation: same gradient, much less memory
        self.act = o.detach().requires_grad_(); return self.act
    def get(self):
        w = self.grad.mean((2, 3), keepdim=True)
        c = F.relu((w * self.act).sum(1, keepdim=True))
        c = F.interpolate(c, size=(256, 256), mode='bilinear', align_corners=False)[:, 0]
        mx = c.flatten(1).max(1)[0].view(-1, 1, 1)
        return (c / (mx + 1e-8)).detach()

def score(out, pm):
    lg = out[:, 1]; m = pm.float(); m = torch.where(m.flatten(1).sum(1, keepdim=True).view(-1, 1, 1) > 0, m, torch.ones_like(m))
    return (lg * m).flatten(1).sum(1)

def run_cam(net, cam, x):
    net.zero_grad(set_to_none=True)
    x = x.clone().requires_grad_(False)
    out = net(x); pm = out.argmax(1) == 1
    s = score(out, pm)
    cam.grad = torch.autograd.grad(s.sum(), cam.act)[0]
    return cam.get(), pm.detach(), s.detach()

@torch.no_grad()
def target(net, x, pm):
    return score(net(x), pm)

si, sn = map(int, a.shard.split('/')); names = a.models.split(',')
todo = [(m, k) for m in names for k in range(5)]
part = lambda m, k: os.path.join(a.out_dir, f'part_{m}_f{k}.csv.gz')
old = {os.path.basename(f): f for f in glob.glob(os.path.join(a.inputs, '**', 'part_*_f?.csv.gz'), recursive=True)}
examples = {}; t0 = time.time()
dil = np.stack([binary_dilation(g, iterations=3) for g in gt])
if not a.merge:
    for model, k in todo[si::sn]:
        if os.path.exists(part(model, k)) or os.path.basename(part(model, k)) in old: print(f'{model} f{k} already done'); continue
        if a.deadline and time.time() > a.deadline: print('deadline reached, stopping'); break
        assert len(runs.get(model, {})) == 5, f'{model}: need 5 folds'
        rows = []
        s = json.load(open(os.path.join(os.path.dirname(runs[model][k]), 'summary.json')))['args']
        net = build_model(s['arch'], s['encoder'], 2, s['decoder_attn'], bool(s['aspp']), pretrained=False)
        net.load_state_dict(torch.load(runs[model][k], map_location='cpu')); net.to(dev).eval().requires_grad_(False)
        for layer_name, layer in [('bottleneck', net.head.aspp), ('decoder', net.head.fuse['1'])]:
            cam = CAM(layer)
            for i0 in range(0, N, a.batch):
                idx = np.arange(i0, min(i0 + a.batch, N))
                x = torch.from_numpy(db.images[idx].astype(np.float32))[:, None].to(dev)
                c, pm, s0 = run_cam(net, cam, x)
                cn = c.cpu().numpy(); g = gt[idx]
                e_in = (cn * g).sum((1, 2)); e_all = cn.sum((1, 2)) + 1e-8
                am = cn.reshape(len(idx), -1).argmax(1)
                pg = dil[idx].reshape(len(idx), -1)[np.arange(len(idx)), am]
                r = pd.DataFrame(dict(model=model, fold=k, layer=layer_name, i=idx, epg=e_in / e_all,
                                      epg_ratio=(e_in / e_all) / (g.mean((1, 2)) + 1e-8), pg=pg, pred_empty=(~pm.flatten(1).any(1)).cpu().numpy()))
                sel = np.where(in_sub[idx])[0]
                if len(sel):
                    xs, cs, ps, ss = x[sel], c[sel], pm[sel], s0[sel].abs() + 1e-6
                    for kk in [5, 10, 20]:
                        n_px = int(256 * 256 * kk / 100)
                        top = cs.flatten(1).topk(n_px, 1).indices
                        rnd = torch.stack([torch.randperm(256 * 256, device=dev)[:n_px] for _ in range(len(sel))])
                        for nm, ind in [('top', top), ('rand', rnd)]:
                            xd = xs.clone().flatten(1); xd.scatter_(1, ind, 0.0); xd = xd.view_as(xs)
                            drop = ((s0[sel] - target(net, xd, ps)) / ss).cpu().numpy()
                            r.loc[r.index[sel], f'del_{nm}_{kk}'] = drop
                    cnz, _, _ = run_cam(net, cam, xs + 0.1 * torch.randn_like(xs))
                    r.loc[r.index[sel], 'stab_cos'] = F.cosine_similarity(cs.flatten(1), cnz.flatten(1), dim=1).cpu().numpy()
                rows.append(r)
                if k == 0 and i0 == 0:
                    examples[f'{model}_{layer_name}'] = cn[:8]
            cam.h1.remove()
        pd.concat(rows, ignore_index=True).to_csv(part(model, k) + '.tmp', index=False, compression='gzip'); os.replace(part(model, k) + '.tmp', part(model, k))
        if k == 0: np.savez_compressed(os.path.join(a.out_dir, f'examples_{model}.npz'), **{q: v for q, v in examples.items() if q.rsplit('_', 1)[0] == model})
        print(f'{model} f{k} done, {(time.time() - t0) / 60:.1f} min since start', flush=True)
        del net; torch.cuda.empty_cache()
    sys.exit()

have = {(m, k): part(m, k) if os.path.exists(part(m, k)) else old.get(os.path.basename(part(m, k))) for m, k in todo}
miss = [mk for mk, f in have.items() if not f]
if miss: print('NOT FINISHED, missing:', miss, '- attach this output as input and run again')
R = pd.concat([pd.read_csv(f) for f in have.values() if f], ignore_index=True)
R['file'] = np.array(db.files)[R.i]; R['patient_id'] = np.array(db.patient)[R.i]; R['phase'] = np.array(db.phase)[R.i]
if a.test_results:
    for m in R.model.unique():
        f = os.path.join(a.test_results, m, 'test_results_ensemble.csv')
        if os.path.exists(f):
            d = pd.read_csv(f).set_index('file')
            q = R.model == m; dice = d.Dice.reindex(R.file[q]).values; empty = d.empty_pred.reindex(R.file[q]).values
            R.loc[q, 'group'] = np.select([empty == 1, dice < .2, dice >= .5], ['empty', 'failure', 'success'], 'partial')
R.to_csv(os.path.join(a.out_dir, 'gradcam_slices.csv.gz'), index=False)
cols = ['epg', 'epg_ratio', 'pg'] + [c for c in R if c.startswith(('del_', 'stab'))]
pf = R.groupby(['model', 'layer', 'fold', 'patient_id'])[cols].mean().groupby(['model', 'layer', 'fold']).mean()   # patient mean per fold
S = pf.groupby(['model', 'layer']).agg(['mean', 'std'])
S.columns = [f'{c}_{s}' for c, s in S.columns]; S.to_csv(os.path.join(a.out_dir, 'gradcam_summary.csv'))
print('\nmean over the 5 fold models of patient-mean values (SD in gradcam_summary.csv)\n', pf.groupby(['model', 'layer']).mean().round(3).to_string())
if 'group' in R:
    print('\nby ensemble Dice group (slice means)\n', R.groupby(['model', 'layer', 'group'])[['epg', 'pg', 'stab_cos']].mean().round(3).to_string())
