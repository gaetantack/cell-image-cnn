# Seeing cells: CNNs for cell-cycle phase from label-free images

Course project 19, *Introduction to AI for Scientists* (Ghent University, 2026), by Gaetan Tack.

Can we tell the cell-cycle phase of a single Jurkat cell from its **brightfield and darkfield** imaging flow cytometry images, without the DNA stain that was used to make the labels?

We compare a **random forest on 28 hand-crafted features** with three CNNs: a **small CNN** trained from scratch, a **ResNet18 trained from scratch** and a **ResNet18 pretrained on ImageNet**. We then look at what the networks learned (UMAP, pseudotime, Grad-CAM, masking).

- **Main task:** 4 classes (G1, S, G2, mitosis). Secondary: all 7 phases.
- **Plan, rules and every decision taken during the project:** [`PROJECT.md`](PROJECT.md).
- **AI use:** code was written with an AI coding assistant (Claude Code); [`CLAUDE.md`](CLAUDE.md) holds the rules it had to follow. See the AI-use statement in the paper.

## Headline result (test set, evaluated once on 7 Nov 2026, tag `test-frozen`)

4-class macro-F1, mean ± SD over 3 seeds (from [`results/table_test_summary.md`](results/table_test_summary.md)):

| Model | Macro-F1 | Mitosis recall |
|---|---|---|
| Chance (stratified) | 0.257 ± 0.006 | 0.03 |
| Random forest (hand-crafted features) | 0.659 ± 0.004 | 0.31 |
| SmallCNN (scratch) | 0.746 ± 0.003 | 0.64 |
| ResNet18 (scratch) | 0.735 ± 0.004 | 0.60 |
| **ResNet18 (ImageNet-pretrained)** | **0.776 ± 0.004** | **0.77** |

Every other number in the paper (learning curve, augmentation, UMAP, Grad-CAM, masking) is a **validation** number.

## Data (not included in this repository)

We use the public Jurkat cell-cycle dataset of Eulenberg et al. (2017, *Nature Communications*, [doi:10.1038/s41467-017-00623-3](https://doi.org/10.1038/s41467-017-00623-3)): 32,266 cells, 66 × 66 pixel images, 7 phases. It is published as **BBBC048** in the Broad Bioimage Benchmark Collection.

1. Download it from [bbbc.broadinstitute.org/BBBC048](https://bbbc.broadinstitute.org/BBBC048) (the original authors' repository, [github.com/theislab/deepflow](https://github.com/theislab/deepflow), links to the same data).
2. Unzip it so that the class folders end up here:
   ```
   data/raw/BBBC048v1/CellCycle/G1/<id>_Ch3.ome.jpg   (and S, G2, Prophase, Metaphase, Anaphase, Telophase)
   ```
   Only channels `Ch3` (brightfield) and `Ch6` (darkfield) are used. `Ch4` (the DNA stain) made the labels and is never used as input.

The `data/` folder is ignored by Git, so the images are never uploaded.

## How to reproduce

You need [conda](https://docs.conda.io) (Miniconda is enough). Run all commands from the main folder of this repository.

```bash
# 1. Install the exact software versions
conda env create -f environment.yml
conda activate cell-image-cnn

# 2. Check that the code works (takes about a minute)
pytest -q

# 3. Random forest
python -m scripts.compute_features      # computes the 28 hand-crafted features per cell
python -m scripts.run_rf                # tunes and trains the random forest

# 4. CNNs: the exact training runs are listed in the queue files
python -m src.train --help              # all options for one training run
bash scripts/queue_run4.sh              # example: one of the queues that was used (see below)

# 5. Figures and tables: one script each (see the table below)
python -m scripts.fig_learning_curve --prefix n2_   # example: Fig 3 (run 2)
```

- The train/validation/test split is fixed in [`splits/splits.json`](splits/splits.json) (70/15/15, seed 42) and is never regenerated.
- All settings (paths, seeds, hyperparameters) are in [`src/config.py`](src/config.py).
- Every training run adds one row to [`results/experiments.csv`](results/experiments.csv).
- The test split is evaluated only by `scripts/final_test.py`, which refuses to run a second time. It was run once; the outputs are in `results/test_results.csv` and `results/preds/finaltest_test/`.
- Training was done on a Mac (Apple GPU, `mps`). Results on other hardware can differ slightly.

**Which queue file is which run:** `queue_phase3.sh` and `queue_phase5.sh` = run 1 (pilot, replaced); `queue_run2_*.sh` = run 2 (the main models, learning curve and augmentation × balancing); `queue_run4*.sh` = run 4 (masking and extra checks); `queue_common.sh` holds shared helpers. Finished runs are skipped, so a queue can be restarted safely.

## Paper figures and tables: which file, which script

| Paper item | File | Made by | Research question |
|---|---|---|---|
| Fig 1 | `figures/fig1_cells_val` | `scripts/fig1_cells.py` | Setup: example cells, class counts |
| Table 1 | `results/table1_methods.md` | `scripts/make_table1.py` | Overview of the models |
| Fig 2 | `figures/fig2_test` | `scripts/fig_final.py --split test` | RQ1: models compared (test) |
| Table 2 | `results/table2_test.md` | `scripts/make_table2_test.py` | RQ1: test metrics + Eulenberg et al. 2017 for reference |
| Fig 3 | `figures/learning_curve_val_run2` | `scripts/fig_learning_curve.py` | RQ2: few labelled cells, pretrained vs scratch |
| Table 3 | `results/run2_phaseA_val.md` | `scripts/choose_aug_bal.py` | RQ3: augmentation × class balancing |
| Fig 4A | `figures/umap_val_run2` | `scripts/fig_umap.py` | RQ4: UMAP of features and embeddings |
| Fig 4B | `figures/pseudotime_val_run2` | `scripts/pseudotime.py` | RQ4: pseudotime |
| Fig 5A | `figures/gradcam_val_correct_wrong_run2` | `scripts/fig_gradcam.py --correct-wrong` | RQ5: where the network looks |
| Fig 5B | `figures/fig6b_masking_val` | `scripts/fig_masking.py` | RQ5: cell only vs background only |

Each figure exists as PNG and PDF. The other files in `figures/` are extra views that are not in the paper: validation versions of Fig 2 (`fig2_val`, `model_comparison_val_run2`), confusion matrices, the augmentation plot (`phaseA_val_run2`), full Grad-CAM grids, masking details, training curves and random-forest feature importance.

## What is in each folder

| Folder | What it is |
|---|---|
| `src/` | The machinery: loading images, features, models, training, metrics (`evaluate.py`), settings (`config.py`). Not run directly. |
| `scripts/` | The entry points: one script per experiment, figure or table, plus the `queue_*.sh` run queues. |
| `tests/` | Automatic checks of the code (`pytest`). |
| `splits/` | The fixed train/val/test split. |
| `results/` | All numbers: `experiments.csv` (log of every run), summary tables, `preds/` (saved predictions of every run). |
| `figures/` | All figures, each made by a script in `scripts/`. |

Results without `_run2` in their name come from run 1, the pilot that found a darkfield left/right problem; they are kept for the record. Early data-check figures, overnight run logs and draft notes were removed on 14 Dec 2026 to keep the repository readable; they remain available at the tag [`test-frozen`](../../tree/test-frozen).
