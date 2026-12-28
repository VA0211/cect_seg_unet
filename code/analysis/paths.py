"""Folders used by the analysis scripts, set with environment variables.
CECT_RESULTS  folder with the result files (see README.md in this folder), default: current folder
CECT_RUNS     training runs <RUN>/f<k>/ (summary.json, history.csv, val_eval/), default: $CECT_RESULTS/runs
CECT_EXTRA    runs of the ablations, <RUN>_f<k>/ (_neg and _C2), default: $CECT_RESULTS/runs_extra
CECT_NPY      npy_dataset folder, default: $CECT_RESULTS/npy_dataset
CECT_OUT      output folder, default: $CECT_RESULTS/out"""
import os
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]
SPLIT = CODE / 'splits' / 'cv5_lockbox.csv'
ROOT = Path(os.environ.get('CECT_RESULTS', '.')).resolve()
RUNS = Path(os.environ.get('CECT_RUNS', ROOT / 'runs'))
EXTRA = Path(os.environ.get('CECT_EXTRA', ROOT / 'runs_extra'))
NPY = Path(os.environ.get('CECT_NPY', ROOT / 'npy_dataset'))
OUT = Path(os.environ.get('CECT_OUT', ROOT / 'out')); OUT.mkdir(parents=True, exist_ok=True)
