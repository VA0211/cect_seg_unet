"""Revision 2: volume-level (3D) evaluation and false positives, run on Kaggle with the original NIfTI files.

For every phase volume of the 56 lockbox test patients and of the 83 non-cancer (CN) subjects, the slices that
contain liver (liver mask) or tumour are preprocessed exactly as when npy_dataset was built (cect-1-data-test.ipynb:
per-slice z-score, zoom(order=1) to 256 x 256, float16; mask zoomed the same way and truncated to int), then
segmented by the 5 fold models of each model; the ensemble (mean softmax > 0.5) is evaluated.

Checks first: rebuilt tumour slices must match npy_dataset (same mask, image within float16 rounding), and the
2D patient Dice on tumour slices must reproduce test_cv.py (printed next to each other).

Outputs (out_dir):
  volumes.csv  one row per model x volume x variant (raw | liver: prediction restricted to the liver mask, holes filled and grown 5 px in-plane)
               3D Dice, HD95/ASSD in mm, volumes in mL, lesion detection (3D components, 26-connectivity),
               false-positive components, tumour-free slices with any prediction
  check_npy.csv, check_2d.csv, errors.csv, pred_<model>.npz (packed masks of the first model, raw variant)
"""
import argparse, glob, json, os, re, sys, time
import numpy as np, pandas as pd, torch, nibabel as nib
from scipy.ndimage import zoom, label as cc_label, generate_binary_structure, binary_dilation, binary_fill_holes
from medpy import metric

p = argparse.ArgumentParser()
p.add_argument('--code', default='/kaggle/working/cect_seg_unet/code')
p.add_argument('--inputs', default='/kaggle/input')
p.add_argument('--out_dir', default='/kaggle/working/eval3d')
p.add_argument('--models', default='', help='comma list; default: every run with 5 folds found in the inputs')
p.add_argument('--limit', type=int, default=0, help='first N volumes only (smoke test)')
p.add_argument('--batch', type=int, default=32)
a = p.parse_args()
sys.path.insert(0, a.code)
from networks.cv_models import build_model
os.makedirs(a.out_dir, exist_ok=True)
p_dev = 'cuda' if torch.cuda.is_available() else 'cpu'
dev = torch.device(p_dev)
S = 256

# ---------------- files ----------------
nii = {}  # 'P0001_ct_C1' -> path of the .nii(.gz) file (also when it sits in a folder named P0001_ct_C1.nii)
for root, dirs, files in os.walk(a.inputs):
    for f in files:
        if f.endswith(('.nii', '.nii.gz')):
            par = os.path.basename(root)
            key = par[:-4] if par.endswith('.nii') else re.sub(r'\.nii(\.gz)?$', '', f)
            nii.setdefault(key, os.path.join(root, f))
meta = sorted(glob.glob(os.path.join(a.inputs, '**', 'patient_data.csv'), recursive=True))
assert meta, 'patient_data.csv not found in the inputs'
df = pd.read_csv(meta[0])
key = lambda pth: None if not isinstance(pth, str) else re.sub(r'\.nii(\.gz)?$', '', os.path.basename(pth))
sp = pd.read_csv(os.path.join(a.code, 'splits', 'cv5_lockbox.csv'))
test_ids = set(sp.patient_id[sp.role == 'test'])
df['group'] = np.where(df.patient_id.isin(test_ids), 'test', np.where(df.cancer_type == 'CN', 'CN', None))
df = df[df.group.notna()].reset_index(drop=True)
for c in ['ct_path', 'mask_path', 'liver_mask_path']:
    df[c + '_k'] = df[c].map(lambda x: nii.get(key(x)) if key(x) else None)
print(f'NIfTI files found: {len(nii)} | volumes: test {sum(df.group == "test")}, CN {sum(df.group == "CN")}')
print('missing CT:', df.ct_path_k.isna().sum(), '| missing tumour mask (test):', (df.mask_path_k.isna() & (df.group == 'test')).sum(),
      '| missing liver mask:', df.liver_mask_path_k.isna().sum())
if a.limit:
    df = pd.concat([df[df.group == 'test'].head(a.limit), df[df.group == 'CN'].head(a.limit)])

# ---------------- models ----------------
runs = {}
for f in glob.glob(os.path.join(a.inputs, '**', 'best.pth'), recursive=True):
    m = re.match(r'(.+)_f([0-4])$', os.path.basename(os.path.dirname(f)))
    if m and os.path.exists(os.path.join(os.path.dirname(f), 'summary.json')):
        runs.setdefault(m[1], {})[int(m[2])] = f
want = a.models.split(',') if a.models else sorted(r for r, v in runs.items() if len(v) == 5)
models = {}
for r in want:
    assert len(runs.get(r, {})) == 5, f'{r}: need 5 folds, found {sorted(runs.get(r, {}))}'
    nets = []
    for k in range(5):
        s = json.load(open(os.path.join(os.path.dirname(runs[r][k]), 'summary.json')))['args']
        net = build_model(s['arch'], s['encoder'], 2, s['decoder_attn'], bool(s['aspp']), pretrained=False)
        net.load_state_dict(torch.load(runs[r][k], map_location='cpu')); nets.append(net.to(dev).eval())
    models[r] = nets
print('models:', list(models))
assert models

# ---------------- preprocessing (as in cect-1-data-test.ipynb) ----------------
def load(path):
    x = nib.load(path); arr = np.asanyarray(x.dataobj)
    if arr.ndim == 5: arr = arr[:, :, :, 0, 0]
    elif arr.ndim == 4: arr = arr[:, :, :, 0]
    return arr, x.header.get_zooms()[:3]

def prep_img(sl):
    sl = sl.astype(np.float32)
    sl = (sl - np.mean(sl)) / (np.std(sl) + 1e-8)
    return zoom(sl, (S / sl.shape[0], S / sl.shape[1]), order=1).astype(np.float16)

def prep_msk(sl):
    sl = (sl > 0).astype(np.float32)
    return zoom(sl, (S / sl.shape[0], S / sl.shape[1]), order=1).astype(np.int64).astype(np.uint8)  # torch .long() truncates

@torch.no_grad()
def predict(nets, imgs):
    prob = np.zeros(imgs.shape, np.float32)
    for i in range(0, len(imgs), a.batch):
        x = torch.from_numpy(imgs[i:i + a.batch].astype(np.float32))[:, None].to(dev)
        acc = 0
        for n in nets:
            with torch.autocast(p_dev, dtype=torch.float16, enabled=p_dev == 'cuda'):
                o = n(x)
            acc = acc + torch.softmax(o.float(), 1)[:, 1]
        prob[i:i + a.batch] = (acc / len(nets)).cpu().numpy()
    return prob > 0.5

ST = generate_binary_structure(3, 3)
def lesions(pred, gt):
    lp, npd = cc_label(pred, ST); lg, ng = cc_label(gt, ST)
    det = len(np.unique(lg[pred & (lg > 0)]))
    fp = npd - len(np.unique(lp[gt & (lp > 0)]))
    return ng, det, npd, fp

def vol_metrics(pred, gt, sp3, mlv, free):
    r = dict(gt_ml=gt.sum() * mlv, pred_ml=pred.sum() * mlv)
    ng, det, npd, fp = lesions(pred, gt)
    r.update(gt_lesions=ng, detected=det, pred_comps=npd, fp_comps=fp,
             fp_ml=(pred & ~binary_dilation(gt, ST, iterations=1)).sum() * mlv if gt.any() else pred.sum() * mlv,
             free_slices=int(free.sum()), free_slices_with_pred=int((pred[free].reshape(free.sum(), -1).any(1)).sum()) if free.any() else 0)
    if gt.any():
        tp = (pred & gt).sum(); r['dice3d'] = 2 * tp / (pred.sum() + gt.sum())
        r['hd95_mm'] = metric.binary.hd95(pred, gt, voxelspacing=sp3) if pred.any() else np.nan
        r['assd_mm'] = metric.binary.assd(pred, gt, voxelspacing=sp3) if pred.any() else np.nan
    return r

# ---------------- check against npy_dataset ----------------
npy = sorted(glob.glob(os.path.join(a.inputs, '**', 'npy_dataset', 'images'), recursive=True))
npy_idx = {f.split('_', 1)[1]: os.path.join(npy[0], f) for f in os.listdir(npy[0])} if npy else {}
chk = []

rows, errs, c2d, keep = [], [], [], {}
first = next(iter(models))
t0 = time.time()
for vi, v in enumerate(df.itertuples()):
    tag = f'{v.patient_id}_{v.phase}'
    try:
        assert v.ct_path_k, 'CT missing'
        ct, zz = load(v.ct_path_k)
        tum = load(v.mask_path_k)[0] if (v.group == 'test' and v.mask_path_k) else None
        if v.group == 'test': assert tum is not None, 'tumour mask missing'
        liv = load(v.liver_mask_path_k)[0] if v.liver_mask_path_k else None
        if liv is not None and liv.shape[:3] != ct.shape[:3]: errs.append(dict(volume=tag, error=f'liver mask shape {liv.shape} vs CT {ct.shape}')); liv = None
        if tum is not None: assert tum.shape[:3] == ct.shape[:3], f'mask shape {tum.shape} vs CT {ct.shape}'
        zl = np.any(liv > 0, axis=(0, 1)) if liv is not None else np.ones(ct.shape[2], bool)
        zt = np.any(tum > 0, axis=(0, 1)) if tum is not None else np.zeros(ct.shape[2], bool)
        zs = np.where(zl | zt)[0]
        imgs = np.stack([prep_img(ct[:, :, z]) for z in zs])
        gt = np.stack([prep_msk(tum[:, :, z]) for z in zs]).astype(bool) if tum is not None else np.zeros(imgs.shape, bool)
        lv = np.stack([prep_msk(liv[:, :, z]) for z in zs]).astype(bool) if liv is not None else None
        tumour_sl = zt[zs]
        if lv is not None:   # liver masks may leave the tumour out: fill holes per slice, then grow 5 px in-plane
            st2 = np.zeros((3, 3, 3), bool); st2[1] = generate_binary_structure(2, 1)
            lvf = binary_dilation(np.stack([binary_fill_holes(x) for x in lv]), st2, iterations=5)
        if npy and v.group == 'test' and len(chk) < 400:   # npy files exist only for tumour slices
            for j in np.where(tumour_sl)[0][:3]:
                f = npy_idx.get(f'{v.patient_id}_{v.phase}_{zs[j]:04d}.npy')
                if f:
                    ri = np.load(f).astype(np.float32); rm = np.load(os.path.join(os.path.dirname(os.path.dirname(f)), 'masks', os.path.basename(f)))
                    chk.append(dict(file=os.path.basename(f), img_maxdiff=float(np.abs(ri - imgs[j].astype(np.float32)).max()),
                                    mask_equal=bool((rm.astype(bool) == gt[j]).all())))
        sp3 = (zz[0] * ct.shape[0] / S, zz[1] * ct.shape[1] / S, zz[2]); mlv = np.prod(sp3) / 1000
        free = ~gt.reshape(len(gt), -1).any(1)
        for m, nets in models.items():
            pr = predict(nets, imgs)
            if m == first and v.group == 'test': keep[tag] = (zs, np.packbits(pr, axis=-1))
            if v.group == 'test' and tumour_sl.any():   # 2D check: patient Dice on tumour slices, like test_cv.py
                for j in np.where(tumour_sl)[0]:
                    ps, gs = pr[j].sum(), gt[j].sum(); c2d.append(dict(model=m, patient_id=v.patient_id, Dice=2 * (pr[j] & gt[j]).sum() / (ps + gs) if ps + gs else 1.0))
            for var, pp in [('raw', pr)] + ([('liver', pr & lvf)] if lv is not None else []):
                r = dict(model=m, variant=var, group=v.group, patient_id=v.patient_id, phase=v.phase, cancer_type=v.cancer_type,
                         n_slices=len(zs), shape=str(ct.shape), spacing=str(tuple(round(float(s), 3) for s in sp3)))
                if lv is not None and gt.any():
                    r.update(gt_in_liver_mask=(gt & lv).sum() / gt.sum(), gt_in_liver_filled=(gt & lvf).sum() / gt.sum())
                r.update(vol_metrics(pp, gt, sp3, mlv, free)); rows.append(r)
    except Exception as e:
        errs.append(dict(volume=tag, error=repr(e)[:300]))
    if vi % 20 == 0:
        print(f'{vi + 1}/{len(df)} volumes, {(time.time() - t0) / 60:.1f} min, errors {len(errs)}', flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(a.out_dir, 'volumes.csv'), index=False)

R = pd.DataFrame(rows); R.to_csv(os.path.join(a.out_dir, 'volumes.csv'), index=False)
pd.DataFrame(errs, columns=['volume', 'error']).to_csv(os.path.join(a.out_dir, 'errors.csv'), index=False)
C = pd.DataFrame(chk); C.to_csv(os.path.join(a.out_dir, 'check_npy.csv'), index=False)
D = pd.DataFrame(c2d); D.to_csv(os.path.join(a.out_dir, 'check_2d.csv'), index=False)
np.savez_compressed(os.path.join(a.out_dir, f'pred_{first}.npz'), **{k + '_z': z for k, (z, _) in keep.items()}, **{k: b for k, (_, b) in keep.items()})
print(f'\ndone in {(time.time() - t0) / 60:.1f} min, {len(errs)} errors (errors.csv)')
if len(C):
    print(f'npy check: {len(C)} slices, masks equal {C.mask_equal.mean() * 100:.1f}%, image max diff {C.img_maxdiff.max():.4f}')
else:
    print('npy check skipped (attach npy_dataset to run it)')
if len(D):
    print('2D patient Dice on tumour slices (should equal test_cv.py ensemble):', D.groupby(['model', 'patient_id']).Dice.mean().groupby('model').mean().round(4).to_dict())
if len(R):
    t = R[(R.group == 'test')].groupby(['model', 'variant']).agg(dice3d=('dice3d', 'mean'), hd95_mm=('hd95_mm', 'mean'),
        det=('detected', 'sum'), les=('gt_lesions', 'sum'), fp_comps=('fp_comps', 'mean'), free_fp=('free_slices_with_pred', 'sum'), free=('free_slices', 'sum'))
    t['lesion_sens'] = t.det / t.les; t['free_slice_fp_rate'] = t.free_fp / t.free
    if 'gt_in_liver_mask' in R:
        g = R[(R.group == 'test') & (R.variant == 'raw') & (R.model == first)]
        print(f'tumour voxels inside the liver mask: {g.gt_in_liver_mask.mean():.3f} (filled + 5 px: {g.gt_in_liver_filled.mean():.3f})')
    print('\nTEST volumes\n', t.round(3).to_string())
    n = R[R.group == 'CN'].assign(any_pred=lambda x: x.pred_ml > 0).groupby(['model', 'variant']).agg(
        volumes=('any_pred', 'size'), with_pred=('any_pred', 'mean'), fp_ml=('fp_ml', 'mean'), fp_comps=('fp_comps', 'mean'),
        slice_fp_rate=('free_slices_with_pred', 'sum'))
    n['slice_fp_rate'] = n.slice_fp_rate / R[R.group == 'CN'].groupby(['model', 'variant']).free_slices.sum()
    print('\nNON-CANCER volumes\n', n.round(3).to_string())
