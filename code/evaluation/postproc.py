"""Revision 2: post-processing of whole-volume predictions to cut false positives, chosen on the dev folds only.

Same volumes, slices and preprocessing as eval3d.py. Steps (run in this order, see the notebook):
  --step index   lists the input files once (index.json)
  --step dev     222 dev patients, out-of-fold (the fold model that did not train on the patient); every rule is scored
                   t    probability threshold               0.5 .. 0.9
                   ms   minimum 3D component size (voxels)  0 .. 12800
                   liv  keep only components with >= 50% of their voxels in the liver mask (filled, grown 5 px)
  --step select  fixes two rules per model from the dev results only:
                   dice  highest dev patient-level 3D Dice
                   sens  lowest dev false-positive rate on tumour-free slices among the rules that lose at most
                         2 points of lesion sensitivity and no 3D Dice against the baseline
  --step final   56 test patients and 83 CN subjects, 5-fold ensemble; only baseline, dice and sens are scored
  --step summary prints the tables
dev and final accept --shard i/n (one process per GPU), save after every 10 volumes, stop cleanly at --deadline and
skip volumes already done (in out_dir, or in an earlier output attached as input).
HD95/ASSD are in original-grid voxels (the NIfTI headers carry a placeholder spacing).
"""
import argparse, glob, json, os, re, shutil, sys, time, itertools
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from scipy.ndimage import (zoom, label as cc_label, generate_binary_structure, binary_dilation, binary_erosion,
                           binary_fill_holes, distance_transform_edt, find_objects)

S = 256
TS = [0.5, 0.6, 0.7, 0.8, 0.9]
MS = [0, 25, 50, 100, 200, 400, 800, 1600, 3200, 6400, 12800]
LIV = [False, True]
BASE = (0.5, 0, False)
SENS_LOSS = 0.02
ST = generate_binary_structure(3, 3)
ST1 = generate_binary_structure(3, 1)


def comp_table(pred, gt, lg, ng, lvf, free):
    """Per predicted component: size, GT overlap, liver fraction; pairs (component, GT lesion), (component, free slice)."""
    lp, n = cc_label(pred, ST)
    idx = np.flatnonzero(lp); c = lp.ravel()[idx].astype(np.int64)
    size = np.bincount(c, minlength=n + 1)
    gtov = np.bincount(c[gt.ravel()[idx]], minlength=n + 1)
    livf = np.bincount(c[lvf.ravel()[idx]], minlength=n + 1) / np.maximum(size, 1) if lvf is not None else np.ones(n + 1)
    g = lg.ravel()[idx]; m = g > 0
    gp = np.nonzero(np.bincount(c[m] * (ng + 1) + g[m], minlength=(n + 1) * (ng + 1)).reshape(n + 1, ng + 1))
    Z = len(free); z = idx // (pred.shape[1] * pred.shape[2]); m = free[z]
    zp = np.nonzero(np.bincount(c[m] * Z + z[m], minlength=(n + 1) * Z).reshape(n + 1, Z))
    return lp, size, gtov, livf, gp, zp


def kept(tab, ms, liv):
    keep = tab[1] >= ms
    if liv: keep = keep & (tab[3] >= 0.5)
    keep[0] = False
    return keep


def rule_metrics(tab, ms, liv, gt_vox, ng, nfree):
    lp, size, gtov, livf, gp, zp = tab
    keep = kept(tab, ms, liv)
    pv = int(size[keep].sum()); tp = float(gtov[keep].sum())
    return dict(gt_vox=int(gt_vox), pred_vox=pv, dice3d=2 * tp / (pv + gt_vox) if gt_vox else np.nan,
                gt_lesions=ng, detected=len(np.unique(gp[1][keep[gp[0]]])), kept_comps=int(keep.sum()),
                fp_comps=int((keep & (gtov == 0)).sum()), free_slices=nfree,
                free_slices_with_pred=len(np.unique(zp[1][keep[zp[0]]])))


def surface_metrics(a, b, sp):
    """HD95 and ASSD, same definition as medpy, on the common bounding box."""
    if not a.any() or not b.any(): return np.nan, np.nan
    bb = find_objects((a | b).astype(np.uint8))[0]
    a, b = a[bb], b[bb]
    sa, sb = a & ~binary_erosion(a, ST1), b & ~binary_erosion(b, ST1)
    dab = distance_transform_edt(~sb, sampling=sp)[sa]; dba = distance_transform_edt(~sa, sampling=sp)[sb]
    d = np.hstack([dab, dba])
    return float(np.percentile(d, 95)), float(d.mean())


def load(path):
    import nibabel as nib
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
    return zoom(sl, (S / sl.shape[0], S / sl.shape[1]), order=1).astype(np.int64).astype(np.uint8)


def load_volume(v):
    assert v.ct_path_k, 'CT missing'
    ct, zz = load(v.ct_path_k)
    tum = load(v.mask_path_k)[0] if (v.group != 'CN' and v.mask_path_k) else None
    if v.group != 'CN': assert tum is not None, 'tumour mask missing'
    liv = load(v.liver_mask_path_k)[0] if v.liver_mask_path_k else None
    if liv is not None and liv.shape[:3] != ct.shape[:3]: liv = None
    if tum is not None: assert tum.shape[:3] == ct.shape[:3], f'mask shape {tum.shape} vs CT {ct.shape}'
    zl = np.any(liv > 0, axis=(0, 1)) if liv is not None else np.ones(ct.shape[2], bool)
    zt = np.any(tum > 0, axis=(0, 1)) if tum is not None else np.zeros(ct.shape[2], bool)
    zs = np.where(zl | zt)[0]
    imgs = np.stack([prep_img(ct[:, :, z]) for z in zs])
    gt = np.stack([prep_msk(tum[:, :, z]) for z in zs]).astype(bool) if tum is not None else np.zeros(imgs.shape, bool)
    lvf = None
    if liv is not None:
        lv = np.stack([prep_msk(liv[:, :, z]) for z in zs]).astype(bool)
        st2 = np.zeros((3, 3, 3), bool); st2[1] = generate_binary_structure(2, 1)
        lvf = binary_dilation(np.stack([binary_fill_holes(x) for x in lv]), st2, iterations=5)
    return imgs, gt, lvf, (zz[0] * ct.shape[0] / S, zz[1] * ct.shape[1] / S, zz[2])


def find_inputs(root_dir):
    """One walk over the inputs (npy_dataset is skipped: it has about 100,000 small files)."""
    nii, meta, ckpt, parts = {}, [], [], []
    for root, dirs, files in os.walk(root_dir):
        dirs[:] = [d for d in dirs if d != 'npy_dataset']
        for f in files:
            q = os.path.join(root, f)
            if f.endswith(('.nii', '.nii.gz')):
                par = os.path.basename(root)
                nii.setdefault(par[:-4] if par.endswith('.nii') else re.sub(r'\.nii(\.gz)?$', '', f), q)
            elif f == 'patient_data.csv': meta.append(q)
            elif f == 'best.pth': ckpt.append(q)
            elif re.match(r'(dev|final)_part.*\.csv$', f): parts.append(q)
    return nii, sorted(meta), ckpt, parts


def read_parts(files, step):
    out = []
    for f in files:
        if os.path.basename(f).startswith(step + '_part') and os.path.getsize(f): out.append(pd.read_csv(f))
    if not out: return pd.DataFrame()
    return pd.concat(out).drop_duplicates(['model', 'patient_id', 'phase', 't', 'ms', 'liv'] + (['rule'] if step == 'final' else []))


def rates(g):
    return pd.Series(dict(volumes=len(g), dice3d_pat=g.groupby('patient_id').dice3d.mean().mean(),
                          lesion_sens=g.detected.sum() / g.gt_lesions.sum() if g.gt_lesions.sum() else np.nan,
                          fp_comps_mean=g.fp_comps.mean(), fp_comps_median=g.fp_comps.median(),
                          any_pred=(g.pred_vox > 0).mean(), free_fp_rate=g.free_slices_with_pred.sum() / g.free_slices.sum()))


def select(G):
    T = G.groupby(['model', 't', 'ms', 'liv'])[G.columns.tolist()].apply(rates).reset_index()
    sel = {}
    for m, g in T.groupby('model'):
        b = g[(g.t == BASE[0]) & (g.ms == BASE[1]) & (g.liv == BASE[2])].iloc[0]
        d = g.loc[g.dice3d_pat.idxmax()]
        ok = g[(g.lesion_sens >= b.lesion_sens - SENS_LOSS) & (g.dice3d_pat >= b.dice3d_pat)]   # baseline always qualifies
        s = ok.sort_values(['free_fp_rate', 'dice3d_pat'], ascending=[True, False]).iloc[0]
        sel[m] = {k: [float(r.t), int(r.ms), bool(r.liv)] for k, r in [('baseline', b), ('dice', d), ('sens', s)]}
        for k, r in [('baseline', b), ('dice', d), ('sens', s)]:
            print(f'{m:15s} {k:9s} t={r.t} ms={int(r.ms):5d} liver={bool(r.liv)!s:5s} | dev 3D Dice {r.dice3d_pat:.3f}, lesion sens '
                  f'{r.lesion_sens:.3f}, FP comps {r.fp_comps_mean:.1f}, free-slice FP {r.free_fp_rate:.3f}')
        if d.ms == max(MS) or d.t == max(TS): print(f'  NOTE: the dice rule of {m} is at the edge of the grid')
    return T, sel


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--step', required=True, choices=['index', 'dev', 'select', 'final', 'summary'])
    p.add_argument('--code', default='/kaggle/working/cect_seg_unet/code')
    p.add_argument('--inputs', default='/kaggle/input')
    p.add_argument('--out_dir', default='/kaggle/working/postproc')
    p.add_argument('--models', default='r50,r50_cbam,r50_cbam_aspp')
    p.add_argument('--shard', default='0/1')
    p.add_argument('--deadline', type=float, default=0, help='unix time; stop cleanly after it')
    p.add_argument('--limit', type=int, default=0, help='first N volumes per group only (smoke test)')
    p.add_argument('--batch', type=int, default=32)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    si, sn = map(int, a.shard.split('/'))
    names = a.models.split(',')
    pd.set_option('display.width', 250)

    ix = os.path.join(a.out_dir, 'index.json')   # the walk over the inputs is slow on Kaggle: do it once
    if a.step == 'index' or not os.path.exists(ix):
        t0 = time.time(); found = find_inputs(a.inputs)
        if a.step == 'index':
            for q in found[3]: shutil.copy(q, a.out_dir)   # carry earlier results over, so one output holds everything
            json.dump(found, open(ix, 'w'))
        print(f'inputs: {len(found[0])} NIfTI, {len(found[2])} checkpoints, {len(found[3])} earlier result files, {time.time() - t0:.0f} s', flush=True)
        if a.step == 'index': return
    else: found = json.load(open(ix))
    nii, meta, ckpt, old = found
    parts = old + glob.glob(os.path.join(a.out_dir, '*_part*.csv'))
    assert meta, 'patient_data.csv not found in the inputs'
    df = pd.read_csv(meta[0])
    key = lambda x: re.sub(r'\.nii(\.gz)?$', '', os.path.basename(x)) if isinstance(x, str) else None
    sp = pd.read_csv(os.path.join(a.code, 'splits', 'cv5_lockbox.csv')).set_index('patient_id')
    df['group'] = [('CN' if ct == 'CN' else sp.role.get(pid)) for pid, ct in zip(df.patient_id, df.cancer_type)]
    df['fold'] = df.patient_id.map(sp.fold).fillna(-1).astype(int)
    for c in ['ct_path', 'mask_path', 'liver_mask_path']:
        df[c + '_k'] = [nii.get(key(x)) for x in df[c]]
    df = df[df.group.isin(['dev', 'test', 'CN'])]
    if a.limit: df = df.groupby('group').head(a.limit)
    sel_file = os.path.join(a.out_dir, 'selected.json')

    def incomplete(step, D):
        want = df[(df.group == 'dev') if step == 'dev' else (df.group != 'dev')]
        done = set(zip(D.patient_id, D.phase)) if len(D) else set()
        errs = set()
        for f in glob.glob(os.path.join(a.out_dir, f'{step}_errors*.csv')):
            e = pd.read_csv(f); errs |= set(zip(e.patient_id, e.phase))
        return [k for k in zip(want.patient_id, want.phase) if k not in done and k not in errs]

    if a.step == 'select':
        G = read_parts(parts, 'dev'); left = incomplete('dev', G)
        if left: sys.exit(f'dev not finished, {len(left)} volumes left: save this output, attach it as input and run again')
        T, sel = select(G)
        T.to_csv(os.path.join(a.out_dir, 'dev_rules.csv'), index=False)
        json.dump(sel, open(sel_file, 'w'), indent=1); return
    if a.step == 'summary':
        F = read_parts(parts, 'final'); left = incomplete('final', F)
        if left: print(f'WARNING: {len(left)} test/CN volumes not done yet: attach this output as input and run again')
        if len(F):
            F.to_csv(os.path.join(a.out_dir, 'final.csv'), index=False)
            print(F.groupby(['group', 'model', 'rule'])[F.columns.tolist()].apply(rates).round(3).to_string())
            print(F[F.group == 'test'].groupby(['model', 'rule'])[['hd95_vox', 'assd_vox']].median().round(2).to_string())
        return

    # ---------- dev / final ----------
    import torch
    sys.path.insert(0, a.code)
    from networks.cv_models import build_model
    p_dev = 'cuda' if torch.cuda.is_available() else 'cpu'; dev = torch.device(p_dev)
    sel = json.load(open(sel_file)) if a.step == 'final' else None
    runs = {}
    for f in ckpt:
        m = re.match(r'(.+)_f([0-4])$', os.path.basename(os.path.dirname(f)))
        if m and os.path.exists(os.path.join(os.path.dirname(f), 'summary.json')): runs.setdefault(m[1], {})[int(m[2])] = f
    models = {}
    for r in names:
        assert len(runs.get(r, {})) == 5, f'{r}: need 5 folds, found {sorted(runs.get(r, {}))}'
        models[r] = []
        for k in range(5):
            s = json.load(open(os.path.join(os.path.dirname(runs[r][k]), 'summary.json')))['args']
            net = build_model(s['arch'], s['encoder'], 2, s['decoder_attn'], bool(s['aspp']), pretrained=False)
            net.load_state_dict(torch.load(runs[r][k], map_location='cpu')); models[r].append(net.to(dev).eval())

    @torch.no_grad()
    def predict(nets, imgs):
        prob = np.zeros(imgs.shape, np.float32)
        for i in range(0, len(imgs), a.batch):
            x = torch.from_numpy(imgs[i:i + a.batch].astype(np.float32))[:, None].to(dev); acc = 0
            for n in nets:
                with torch.autocast(p_dev, dtype=torch.float16, enabled=p_dev == 'cuda'): o = n(x)
                acc = acc + torch.softmax(o.float(), 1)[:, 1]
            prob[i:i + a.batch] = (acc / len(nets)).cpu().numpy()
        return prob

    D = read_parts(parts, a.step)
    done = set(zip(D.patient_id, D.phase)) if len(D) else set()
    vols = [v for v in df[(df.group == 'dev') if a.step == 'dev' else (df.group != 'dev')].itertuples()]
    vols = [v for v in vols[si::sn] if (v.patient_id, v.phase) not in done]
    print(f'[{a.step} {a.shard}] {len(vols)} volumes to do ({len(done)} already done, all shards), device {p_dev}', flush=True)
    part = os.path.join(a.out_dir, f'{a.step}_part{si}of{sn}_{int(time.time())}.csv')
    err_file = os.path.join(a.out_dir, f'{a.step}_errors{si}of{sn}.csv')
    buf, errs, t0 = [], [], time.time()

    def flush():
        if buf: pd.DataFrame(buf).to_csv(part, mode='a', header=not os.path.exists(part), index=False); buf.clear()
        if errs: pd.DataFrame(errs).to_csv(err_file, index=False)

    with ThreadPoolExecutor(1) as ex:   # load the next volume while the GPU works on this one
        nxt = ex.submit(load_volume, vols[0]) if vols else None
        for vi, v in enumerate(vols):
            fut, nxt = nxt, (ex.submit(load_volume, vols[vi + 1]) if vi + 1 < len(vols) else None)
            try:
                imgs, gt, lvf, sp3 = fut.result()
                lg, ng = cc_label(gt, ST); free = ~gt.any((1, 2)); nfree = int(free.sum()); gv = int(gt.sum()); new = []
                for m in models:
                    prob = predict([models[m][v.fold]] if a.step == 'dev' else models[m], imgs)
                    base = dict(model=m, group=v.group, patient_id=v.patient_id, phase=v.phase, cancer_type=v.cancer_type, fold=v.fold)
                    if a.step == 'dev':
                        for t in TS:
                            tab = comp_table(prob > t, gt, lg, ng, lvf, free)
                            for ms, liv in itertools.product(MS, LIV):
                                new.append(dict(base, t=t, ms=ms, liv=liv, **rule_metrics(tab, ms, liv, gv, ng, nfree)))
                    else:
                        for name, (t, ms, liv) in sel[m].items():
                            tab = comp_table(prob > t, gt, lg, ng, lvf, free)
                            hd, sd = surface_metrics(kept(tab, ms, liv)[tab[0]], gt, sp3)
                            new.append(dict(base, rule=name, t=t, ms=ms, liv=liv, **rule_metrics(tab, ms, liv, gv, ng, nfree), hd95_vox=hd, assd_vox=sd))
                buf.extend(new)
            except Exception as e:
                errs.append(dict(patient_id=v.patient_id, phase=v.phase, error=repr(e)[:300]))
            stop = a.deadline and time.time() > a.deadline
            if (vi + 1) % 10 == 0 or stop or vi + 1 == len(vols): flush()
            if (vi + 1) % 25 == 0 or stop or vi + 1 == len(vols):
                el = (time.time() - t0) / 60
                print(f'[{a.step} {a.shard}] {vi + 1}/{len(vols)}, {el:.1f} min, about {el / (vi + 1) * (len(vols) - vi - 1):.0f} min left, errors {len(errs)}', flush=True)
            if stop:
                if nxt: nxt.cancel()
                print(f'[{a.step} {a.shard}] deadline reached, partial results saved', flush=True); break


if __name__ == '__main__':
    main()
