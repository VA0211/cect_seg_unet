# Statistical analysis of the patient-level experiments

The scripts read result files and print tables, no GPU is needed. Set `CECT_RESULTS` to the folder with the results
(other folders: see `paths.py`), then run for example `python summary_test.py`.

| Script | Reads (in `$CECT_RESULTS`) | Content |
| --- | --- | --- |
| `summary_cv.py` | `runs/<RUN>/f<k>/` | 5-fold cross-validation |
| `summary_test.py` | `test/<RUN>/` (from `test_cv.py`) | held-out test set |
| `test_analysis.py` | `runs/`, `test/`, `npy_dataset/masks` | convergence, contrast phases, failure analysis |
| `eval3d_analysis.py` | `eval3d/eval3d/` (from `evaluation/eval3d.py`) | whole-volume metrics, false positives |
| `postproc_analysis.py` | `postproc/postproc/`, `eval3d/eval3d/` | post-processing |
| `gradcam_analysis.py` | `gradcam/gradcam/`, `test/` | quantitative Grad-CAM |
| `nnunet_analysis.py` | `nnunet/nnunet_2d/`, `nnunet/nnunet_2d_val/`, `test/`, `out/cv_oof_patient_dice.csv` | nnU-Net 2D |
| `nnunet3d_negfp.py` | `nnunet3d/`, `dev_fp/`, `runs/`, `test/` | nnU-Net 3D (fold 0), false positives on tumor-free slices |
| `neg_c2_val.py` | `runs/`, `runs_extra/` | training with tumor-free slices, portal venous phase only (cross-validation) |
| `c2_test.py` | `c2_test/`, `test/` | portal venous phase only (test set) |

The scripts in `../evaluation` need a GPU and the original NIfTI files or `npy_dataset`: `eval3d.py` (whole volumes),
`postproc.py`, `gradcam_quant.py`, `extract_neg.py` (tumor-free slices for `train_cv.py --neg_root`) and `neg_fp.py`.
