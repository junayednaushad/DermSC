# DermSC: A Holistic Selective Classification Benchmark for Dermatology (under review MIDL 2027)

DermSC evaluates confidence scoring functions (CSFs) for selective classification under four distribution shifts in dermatology: modality, sub-class, new-class and population. In-distribution (ID) and distribution-shifted (DS) test data are evaluated together with class-balanced weights.

## Setup

```bash
conda create -n dermsc python=3.12 -y
conda activate dermsc
pip install -r requirements.txt   # run from the repository root
hf auth login                     # DINOv3 and MedSigLIP are gated: request access on Hugging Face first
```

Download the datasets and place (or symlink) them under `data/`:

| Dataset | Folder | Expected contents |
|---|---|---|
| MILK10k | `data/milk10k` | `metadata.csv`, `supplements/training_gt.csv`, `images/` |
| Derm12345 | `data/derm12345` | `derm12345_metadata_{train,test}.csv`, `train/`, `test/` |
| Fitzpatrick17k | `data/fitzpatrick17k` | `fitzpatrick17k.csv`, `images/{md5hash}.jpg` |
| DermaCon-IN | `data/DermaCon-IN` | `METADATA/`, `DATASET/` |

The splits used in the paper are in `splits/`.

## Setup prior to benchmarking

Each stage writes to `outputs/`. Only finetuning and embedding extraction need a GPU. Runs log to Weights & Biases; add `wandb.mode=disabled` to turn this off.

**1. Finetune and extract embeddings.** Repeat for every shift, model and seed 0-4, with the learning rates [below](#shifts-and-models).

```bash
python scripts/finetune.py shift=modality_derm model=vit_b16 seed=0 train.lr=1e-4 tag=lr1e-4
python scripts/extract.py  shift=modality_derm model=vit_b16 seed=0 tag=lr1e-4
```

**2. Extract frozen embeddings.** For `dinov3_vitb16`, `medsiglip_448` and `dermlip_vitb16`, seed 0 only.

```bash
python scripts/extract.py shift=modality_derm model=dinov3_vitb16 seed=0 tag=frozen frozen=true
```

**3. Fit the linear probe and compute the CSFs.** For every run from steps 1 and 2, without and with L2-normalized embeddings.

```bash
for norm in false true; do
  python scripts/probe.py             shift=modality_derm model=vit_b16 seed=0 tag=lr1e-4 probe.normalize=$norm
  python scripts/selective_classification.py shift=modality_derm model=vit_b16 seed=0 tag=lr1e-4 scorer.normalize=$norm
done
```

**4. Bootstrap the test sets.** Once all runs of a shift are finished.

```bash
for shift in modality_derm modality_clin; do
  python scripts/analysis/bootstrap_sc.py --shift $shift --paired --shift-fracs 0.25 0.75 1.0 --jobs 8
done
for shift in subclass newclass population_fitz population_dcon; do
  python scripts/analysis/bootstrap_sc.py --shift $shift --shift-fracs 0.25 0.75 1.0 --jobs 8
done
```

## Reproducing the paper

Tables are written to `results/tables/` and figures to `results/figures/`.

| Result | Command (`python scripts/analysis/...`) |
|---|---|
| Mean ranks (Table 1) | `sc_modality_rank_table.py --shifts all` |
| Regret of CSF selection (Table 2) | `sc_val_select_table.py --relative --split` |
| Effect of normalization (Figure 4) | `sc_norm_decomp.py` |
| MSR and RMD score distributions (Figures 3, 9) | `plot_csf_kde.py` |
| Backbone performance (Tables 8-11) | `probe_latex_table.py` |
| Full CSF results (Tables 15-20) | `sc_latex_table.py --shift <shift> --bootstrap --csfs raw --grouped --evals combined --name combined` |
| Mean rank trajectories (Figures 10, 11) | `plot_rank_flow.py --shifts modality_derm subclass` (compute the ranks first, see below) |


For `newclass`, the full CSF results use `combined_easy` and `combined_hard` in place of `combined`.

The mean rank trajectories need the ranks at every DS weight:

```bash
for shift in modality_derm subclass; do
  for eval in id combined_w25 combined combined_w75 combined_w100; do
    python scripts/analysis/sc_modality_rank_table.py --shifts $shift --eval $eval --weight-suffix
  done
done
```

## Shifts and models

| `shift=` | ID data | DS data |
|---|---|---|
| `modality_derm` / `modality_clin` | MILK10k dermoscopic / clinical | the other modality, same lesions |
| `subclass` | Derm12345, 7 broad classes | 9 held-out sub-classes |
| `newclass` | Derm12345, 17 fine-grained classes | 3 easy and 3 hard held-out classes |
| `population_fitz` / `population_dcon` | Fitzpatrick17k / DermaCon-IN, 11 conditions | the other dataset |

Learning rates, selected by validation macro-F1 on seed 0 from {5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3}:

| `model=` | `modality_derm` | `modality_clin` | `subclass` | `newclass` | `population_fitz` | `population_dcon` |
|---|---|---|---|---|---|---|
| `vit_b16` | 1e-4 | 1e-4 | 5e-5 | 2e-4 | 1e-4 | 2e-4 |
| `resnet50` | 2e-4 | 5e-4 | 1e-3 | 5e-4 | 5e-4 | 5e-4 |
| `dinov3_vitb16` | 2e-5 | 2e-5 | 5e-5 | 5e-5 | 5e-5 | 1e-4 |
| `medsiglip_448` | 5e-5 | 5e-5 | 5e-5 | 2e-4 | 1e-4 | 2e-5 |
| `dermlip_vitb16` | 2e-5 | 1e-5 | 5e-6 | 1e-5 | 2e-5 | 1e-5 |

If you run your own sweep, extract embeddings only for the selected learning rate: the table scripts expect one finetuned tag per model and shift.
