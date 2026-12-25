"""Run many (model, fold) jobs with one protocol: on a server (one job per GPU) and inside the Kaggle notebook
(one job at a time on all GPUs, --all_gpus_per_job, with a session time limit).

  python run_queue.py --data_root ~/cect/npy_dataset --runs_dir ~/cect/runs --gpus 0 \
      --jobs r50_cbam_aspp:2-4 r50:2-4
  add --smoke for a one-minute test, --dry_run to only list the jobs

Finished jobs are skipped and interrupted ones resume from last.pth, so the same command can simply be run again.
Each finished job gives <runs_dir>/zips/<RUN>_f<FOLD>.zip, with the same layout as the Kaggle outputs.
"""
import argparse
import json
import os
import queue
import shlex
import shutil
import subprocess
import sys
import threading
import time
import zipfile

RUNS = {
    'r50': '--arch unet3plus --encoder resnet50',
    'effb3': '--arch unet3plus --encoder efficientnet_b3',
    'swin_t': '--arch unet3plus --encoder swin_tiny',
    'mambavision_t': '--arch unet3plus --encoder mambavision_t',  # needs the mamba kernels (Kaggle, Python 3.11)
    'r50_unet': '--arch unet --encoder resnet50',
    'vanilla_unet': '--arch vanilla_unet',
    'r50_se': '--arch unet3plus --encoder resnet50 --decoder_attn se',
    'r50_cbam': '--arch unet3plus --encoder resnet50 --decoder_attn cbam',
    'r50_aspp': '--arch unet3plus --encoder resnet50 --aspp 1',
    'r50_cbam_aspp': '--arch unet3plus --encoder resnet50 --decoder_attn cbam --aspp 1',
    'r50_C2': '--arch unet3plus --encoder resnet50 --phase C2',
    'r50_cbam_aspp_C2': '--arch unet3plus --encoder resnet50 --decoder_attn cbam --aspp 1 --phase C2',
    # ablation: 30% tumour-free liver slices in every epoch (needs --neg_root)
    'r50_neg': '--arch unet3plus --encoder resnet50 --neg_frac 0.3',
    'r50_cbam_aspp_neg': '--arch unet3plus --encoder resnet50 --decoder_attn cbam --aspp 1 --neg_frac 0.3',
}


def parse_jobs(specs):
    jobs = []
    for s in specs:
        run, folds = s.split(':')
        assert run in RUNS, f'unknown run {run}; known: {list(RUNS)}'
        for part in folds.split(','):
            a, _, b = part.partition('-')
            jobs += [(run, f) for f in range(int(a), int(b or a) + 1)]
    assert all(0 <= f <= 4 for _, f in jobs), 'folds are 0 to 4'
    return list(dict.fromkeys(jobs))


def trained(out):
    f = os.path.join(out, 'summary.json')
    return os.path.exists(f) and json.load(open(f))['status'] != 'time_limit'


def find_previous(roots, tag):
    """Outputs of earlier Kaggle sessions attached as inputs: ('finished' | 'partial' | None, folder)."""
    partial = []
    for root in roots:
        for d, sub, files in os.walk(root):
            sub[:] = [x for x in sub if x not in ('images', 'masks')]
            if os.path.basename(d) != tag:
                continue
            if trained(d) and 'best.pth' in files:
                return 'finished', d
            if 'last.pth' in files:
                h = os.path.join(d, 'history.csv')
                partial.append((sum(1 for _ in open(h)) if os.path.exists(h) else 0, d))
    return ('partial', max(partial)[1]) if partial else (None, None)


def call(script, opts, gpu, logfile):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    with open(logfile, 'a') as fh:
        return subprocess.run([sys.executable, script] + opts, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_root', required=True)
    p.add_argument('--runs_dir', required=True)
    p.add_argument('--jobs', nargs='+', required=True, help='e.g. r50:1-4 r50_se:0,2')
    p.add_argument('--neg_root', default='', help='folder of the tumour-free slices, for the *_neg runs')
    p.add_argument('--gpus', default='0', help='comma list; one job at a time on each GPU')
    p.add_argument('--all_gpus_per_job', action='store_true', help='Kaggle: each job uses all GPUs of --gpus')
    p.add_argument('--session_h', type=float, default=0, help='>0: stop training this many hours after the start')
    p.add_argument('--previous', nargs='*', default=[], help='folders searched for outputs of earlier sessions')
    p.add_argument('--no_zip', action='store_true')
    p.add_argument('--complexity', action='store_true', help='also run model_complexity.py')
    p.add_argument('--smoke', action='store_true', help='a few iterations of each job, outputs deleted')
    p.add_argument('--dry_run', action='store_true')
    a = p.parse_args()
    t0 = time.time()

    def hours_left():
        return a.session_h - (time.time() - t0) / 3600 if a.session_h else 10000.0

    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    data, runs = (os.path.abspath(os.path.expanduser(x)) for x in (a.data_root, a.runs_dir))
    n = len(os.listdir(os.path.join(data, 'images')))
    assert n == 50560, f'{n} files in {data}/images, expected 50560'
    zips = os.path.join(runs, 'zips')
    os.makedirs(runs if a.no_zip else zips, exist_ok=True)
    todo = queue.Queue()
    for run, f in parse_jobs(a.jobs):
        tag, state = f'{run}_f{f}', 'to run'
        if not a.smoke:
            kind, d = find_previous(a.previous, tag)
            if os.path.exists(os.path.join(zips, f'{tag}.zip')) or kind == 'finished':
                state = 'finished, skipped'
            elif kind == 'partial' and not os.path.exists(os.path.join(runs, tag)):
                state = f'continues from {d}'
                if not a.dry_run:
                    shutil.copytree(d, os.path.join(runs, tag))
        print(f'{tag}: {state}', flush=True)
        if not state.startswith('finished'):
            todo.put((run, f))
    if a.dry_run:
        return
    failed, unfinished = [], []

    def do(run, f, gpu):
        tag = f'{run}_f{f}'
        out = os.path.join(runs, ('smoke_' if a.smoke else '') + tag)
        os.makedirs(out, exist_ok=True)
        common = ['--data_root', data, '--split_csv', 'splits/cv5_lockbox.csv', '--fold', str(f)] + shlex.split(RUNS[run])
        logfile = os.path.join(out, f'train_{tag}.txt')
        if not trained(out):
            extra = ['--time_limit_h', f'{hours_left():.3f}']
            if a.neg_root:
                extra += ['--neg_root', os.path.abspath(os.path.expanduser(a.neg_root))]
            if a.smoke:
                extra += ['--cache', '0', '--epochs', '1', '--min_epochs', '1', '--max_iters_per_epoch', '5',
                          '--max_val_batches', '3']
            if call('train_cv.py', common + ['--out_dir', out] + extra, gpu, logfile):
                return f'training failed, see {logfile}'
            if not a.smoke and not trained(out):
                unfinished.append(tag)
                return None
        if a.smoke:
            shutil.rmtree(out)
            return None
        if call('test_cv.py', common + ['--subset', 'val', '--ckpt', os.path.join(out, 'best.pth'), '--names', tag,
                                        '--out_dir', os.path.join(out, 'val_eval')], gpu, logfile):
            return f'evaluation failed, see {logfile}'
        if a.complexity:
            call('model_complexity.py', shlex.split(RUNS[run]) + ['--out', os.path.join(out, 'complexity.json')], gpu,
                 logfile)
        if a.no_zip:
            return None
        tmp = os.path.join(zips, f'.{tag}.tmp')
        with zipfile.ZipFile(tmp, 'w') as z:
            for d, _, fs in os.walk(out):
                for x in fs:
                    q = os.path.join(d, x)
                    z.write(q, os.path.join('runs', tag, os.path.relpath(q, out)))
        os.replace(tmp, os.path.join(zips, f'{tag}.zip'))
        return None

    def worker(gpu):
        while True:
            try:
                run, f = todo.get_nowait()
            except queue.Empty:
                return
            if hours_left() < 1:
                unfinished.append(f'{run}_f{f}')
                continue
            t = time.time()
            print(f'[{time.strftime("%m-%d %H:%M")}] GPU {gpu}: start {run}_f{f}', flush=True)
            try:
                err = do(run, f, gpu)
            except Exception as e:
                err = repr(e)
            if err:
                failed.append(f'{run}_f{f}')
            print(f'[{time.strftime("%m-%d %H:%M")}] GPU {gpu}: {run}_f{f} '
                  f'{"FAILED: " + err if err else "stopped by the time limit" if f"{run}_f{f}" in unfinished else "ok"} '
                  f'({(time.time() - t) / 3600:.2f} h)', flush=True)

    ts = [threading.Thread(target=worker, args=(g.strip(),)) 
          for g in ([a.gpus] if a.all_gpus_per_job else a.gpus.split(','))]
    [t.start() for t in ts]
    [t.join() for t in ts]
    if failed:
        print(f'FAILED: {failed}')
    if unfinished:
        print(f'NOT FINISHED: {unfinished} -> run again (Kaggle: attach the output of this version as an input first)')
    if not failed and not unfinished:
        print('ALL DONE')
    sys.exit(bool(failed))


if __name__ == '__main__':
    main()
