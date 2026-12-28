"""Revision 2 ablation: tumour-free liver slices of the 222 dev patients, for training with negative slices.

Up to --per_vol slices per phase volume, drawn at random (fixed seed) among the slices that contain liver (liver mask)
and no tumour voxel. Preprocessing is that of npy_dataset (postproc.prep_img: per-slice z-score, zoom to 256, float16).
The 56 test patients and the 83 non-cancer subjects are never used.
Outputs: neg_images.npy (N x 256 x 256, float16), neg_index.csv (patient_id, phase, z, fold), neg_errors.csv
"""
import argparse, os, re, time, zlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from postproc import find_inputs, load, prep_img

p = argparse.ArgumentParser()
p.add_argument('--code', default='/kaggle/working/cect_seg_unet/code')
p.add_argument('--inputs', default='/kaggle/input')
p.add_argument('--out_dir', default='/kaggle/working/npy_negatives')
p.add_argument('--per_vol', type=int, default=20)
p.add_argument('--workers', type=int, default=4)


def one(job):
    pid, ph, fold, ctp, mp, lp, n = job
    try:
        assert ctp and mp and lp, f'missing file: ct {bool(ctp)}, tumour mask {bool(mp)}, liver mask {bool(lp)}'
        tum, liv = load(mp)[0], load(lp)[0]
        ct = load(ctp)[0]
        assert ct.shape[:3] == tum.shape[:3] == liv.shape[:3], f'shapes {ct.shape} {tum.shape} {liv.shape}'
        zs = np.where(np.any(liv > 0, axis=(0, 1)) & ~np.any(tum > 0, axis=(0, 1)))[0]
        if len(zs) > n: zs = np.sort(np.random.default_rng(zlib.crc32(f'{pid}_{ph}'.encode())).choice(zs, n, replace=False))
        return pid, ph, fold, zs, np.stack([prep_img(ct[:, :, z]) for z in zs]) if len(zs) else np.zeros((0, 256, 256), np.float16), ''
    except Exception as e:
        return pid, ph, fold, [], np.zeros((0, 256, 256), np.float16), repr(e)[:300]


def main():
    a = p.parse_args(); os.makedirs(a.out_dir, exist_ok=True); t0 = time.time()
    nii, meta, _, _ = find_inputs(a.inputs)
    sp = pd.read_csv(os.path.join(a.code, 'splits', 'cv5_lockbox.csv')); fold = dict(zip(*sp[sp.role == 'dev'][['patient_id', 'fold']].values.T))
    df = pd.read_csv(meta[0]); df = df[df.patient_id.isin(fold)]
    g = lambda x: nii.get(re.sub(r'\.nii(\.gz)?$', '', os.path.basename(x))) if isinstance(x, str) else None
    jobs = [(v.patient_id, v.phase, fold[v.patient_id], g(v.ct_path), g(v.mask_path), g(v.liver_mask_path), a.per_vol) for v in df.itertuples()]
    print(f'{len(jobs)} dev volumes, {len(set(j[0] for j in jobs))} patients, inputs listed in {time.time() - t0:.0f} s', flush=True)
    ix, xs, errs = [], [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (pid, ph, k, zs, x, e) in enumerate(ex.map(one, jobs)):
            if e: errs.append(dict(patient_id=pid, phase=ph, error=e))
            ix += [dict(patient_id=pid, phase=ph, z=int(z), fold=k) for z in zs]; xs.append(x)
            if (i + 1) % 100 == 0 or i + 1 == len(jobs): print(f'{i + 1}/{len(jobs)}, {len(ix)} slices, {(time.time() - t0) / 60:.1f} min, errors {len(errs)}', flush=True)
    X = np.concatenate(xs); I = pd.DataFrame(ix)
    assert len(X) == len(I) and np.isfinite(X).all()
    assert not set(I.patient_id) & set(sp.patient_id[sp.role == 'test'])
    np.save(os.path.join(a.out_dir, 'neg_images.npy'), X); I.to_csv(os.path.join(a.out_dir, 'neg_index.csv'), index=False)
    pd.DataFrame(errs, columns=['patient_id', 'phase', 'error']).to_csv(os.path.join(a.out_dir, 'neg_errors.csv'), index=False)
    print(f'{len(X)} slices, {X.nbytes / 1e9:.2f} GB, {I.patient_id.nunique()} patients; per fold:', I.groupby('fold').size().to_dict(), f'; errors {len(errs)}')


if __name__ == '__main__':
    main()
