# JTT on Waterbirds: replication and two follow-up hypotheses

A replication of **Just Train Twice (JTT)** (Liu et al., 2021, [arXiv:2107.09044](https://arxiv.org/abs/2107.09044)) on the Waterbirds dataset, using the authors' code, plus tests of two hypotheses about why JTT works. **Both hypotheses came out H0.**

This repository holds only my scripts and result summaries. The original JTT code ([anniesch/jtt](https://github.com/anniesch/jtt)) has no license file, so it is **not included**. `scripts/setup_pod.sh` clones it at a pinned commit and applies small compatibility patches.

## Question and hypotheses

JTT trains an ERM model, collects the training examples it gets wrong (the *error set*), and then trains a second model with those examples upweighted by λ. It uses no group labels for training.

**Main hypothesis.** Does class-balanced ERM, which upweights every waterbird and uses no group labels, close more than half of the worst-group accuracy gap between ERM and JTT?

- Fraction closed = (CB − ERM) / (JTT − ERM), on test worst-group accuracy.
- H0: at most half. H1: more than half.

**Mechanism hypothesis (equivalence test).** Is JTT within ±3 points of *matched random upweighting*? Matched random upweights randomly chosen training examples, with the same number of landbirds and waterbirds as JTT's error set for the same seed and setting.

- H0: JTT beats matched random by more than 3 points. H1: within ±3 points.
- The 3-point margin was fixed before running anything. The test is a 90% CI on the paired per-seed differences (JTT − MR), which is TOST at α = 0.05.

## Setup and deviations from the paper

| | This work | Paper |
|---|---|---|
| Code | [anniesch/jtt](https://github.com/anniesch/jtt) at commit `1de6cc5b65e56e8d4db9ad6beb27c3070ba3ee1b` (latest on master, 2022-07-15) + `patch_jtt.py` | same code |
| Hardware / software | RunPod, 4× RTX 4090, PyTorch 2.8.0, Python 3.12 | PyTorch 1.6 (`requirements.txt`) |
| Data | Hugging Face mirror `salman53/waterbirds`, converted by `get_waterbirds_hf.py` | original Stanford download |
| Epochs per run | 150 | 300 |
| Seeds | 0, 1, 2 | — |

- **Compatibility patches** (`patch_jtt.py`, 8 changed lines in 5 files): `np.int` → `int`; `weights_only=False` for `torch.load`; torchvision `weights="IMAGENET1K_V1"` in place of the deprecated `pretrained=True` (same weights); `DataFrame.append` → `pd.concat`; removed an unused import of `torch._utils._accumulate`. None of these changes the training logic.
- **Data.** The Stanford and CodaLab downloads were unreachable from RunPod. The split sizes of the Hugging Face copy (4795 / 1199 / 5794) and its training group counts (3498 / 184 / 56 / 1057) match the original exactly.
- **Epoch cap.** One 300-epoch JTT run at the paper's best setting (lr 1e-5, wd 1, λ 100, seed 0) selected epoch 23, so the 150-epoch cap did not change the selected JTT model.
- **Grid.** Three lr / weight-decay pairs: 1e-3 / 1e-4, 1e-4 / 0.1, 1e-5 / 1. λ ∈ {20, 50, 100} for JTT and matched random, T = 60 (the epoch whose training mistakes form the error set). Class-balanced ERM upweights each waterbird by 2 extra copies (3339 waterbird vs. 3682 landbird examples). Batch size 64, ResNet-50.
- **Model selection** (same rule for every arm). For each run, take the epoch with the best worst-group *validation* accuracy. For each arm and seed, take the setting (lr/wd, and λ) with the best value. Then read off *test* accuracy. As in the paper, selection uses validation group labels.
- **Average accuracy** is weighted by the training group proportions, as in the paper. The unweighted test accuracy is in the `test_avg_unweighted` column of the CSVs.
- **Skipped runs.** At lr 1e-3 the ERM model made no training errors at epoch 60, so the 18 JTT and matched-random runs at that setting were skipped (55 of 73 jobs ran). At lr 1e-4 the error sets had only 2–5 examples.

## How to reproduce

**Time:** `run_all.py` took about **18.5 h on 4× RTX 4090** (see `results/progress.log`). Setup and data download come on top of that.

1. **Start a pod.** Start a RunPod PyTorch pod with GPUs and a network volume mounted at `/workspace`. Results are written there, so they survive if the pod stops. `run_all.py` warns if `/workspace` is not a separate volume and needs roughly 15–30 GB free.
2. **Set up** (in a JupyterLab terminal):
   ```bash
   cd /workspace
   git clone https://github.com/tumbrelpeanuts/jtt-waterbirds-replication.git
   bash jtt-waterbirds-replication/scripts/setup_pod.sh
   ```
   This clones JTT at the pinned commit into `/workspace/jtt`, copies in the scripts, installs packages, applies the patches, downloads Waterbirds, and prints sanity checks. Expect 4795 / 1199 / 5794 images, train groups 3498 / 184 / 56 / 1057, and 0 missing images.
3. **Optional smoke test.** This is a 2-epoch end-to-end check, and its accuracies are not results:
   ```bash
   cd /workspace/jtt && tmux new -s smoke
   bash smoke_test.sh
   ```
4. **Run everything.** Use tmux so it survives a closed browser tab:
   ```bash
   cd /workspace/jtt && tmux new -s main
   python run_all.py              # resumes after a crash; finished runs are kept
   python run_all.py --status     # progress, from another terminal
   python run_all.py --dry-run    # list the 73 jobs without running them
   ```
   One job runs per GPU. When all jobs finish, `run_all.py` calls `summarize.py` and stops the pod. Use `--no-shutdown` to keep it running.
5. **Summarize** (can be run at any time):
   ```bash
   python summarize.py
   ```
   This writes `summary.md`, `selected_runs.csv`, `same_setting_runs.csv` and `all_runs.csv` to `results/CUB/main/`. To look at a single run per epoch, use `python check_results.py results/CUB/main/runs/<arm>/<setting>/s<seed>/model_outputs`.

### Files

| Path | What it is |
|---|---|
| `scripts/setup_pod.sh` | Pod setup: pinned JTT clone, packages, patches, data, checks |
| `scripts/patch_jtt.py` | Compatibility patches for modern PyTorch / NumPy / pandas |
| `scripts/get_waterbirds_hf.py` | Downloads Waterbirds from Hugging Face in the layout the JTT code expects |
| `scripts/smoke_test.sh` | 2-epoch end-to-end test using the repo's own JTT pipeline |
| `scripts/run_all.py` | Runs all arms, builds error sets and matched-random sets, schedules jobs on the GPUs |
| `scripts/summarize.py` | Model selection, results tables, and both hypothesis tests |
| `scripts/check_results.py` | Per-epoch accuracy for one run |
| `results/summary.md` | Full results, as produced by `summarize.py` |
| `results/selected_runs.csv` | The selected model per arm and seed |
| `results/same_setting_runs.csv` | Selected JTT / matched-random models at lr 1e-5, wd 1 (secondary analysis) |
| `results/all_runs.csv` | Best-validation epoch of every finished run |
| `results/errorset_report.csv` | Error-set size and group composition per setting and seed |
| `results/progress.log` | Scheduler log of the full run |

`run_all.py` was edited after the run, but only to change log messages and the time-left estimate. Training, error sets and matched-random sampling are unchanged, which is why `progress.log` shows slightly different warning text.

## Results

Test accuracy of the selected model, mean ± SD over 3 seeds:

| Arm | Worst-group | Average | Selected setting |
|---|---|---|---|
| ERM | 71.2 ± 0.3 | 97.2 | lr 1e-3, wd 1e-4 |
| Class-balanced ERM | 71.8 ± 0.4 | 97.4 | lr 1e-4, wd 0.1 |
| JTT | 88.1 ± 1.5 | 92.5 | lr 1e-5, wd 1, λ 100 / 100 / 50 |
| Matched random | 69.4 ± 2.1 | 97.1 | lr 1e-4, wd 0.1, λ 100 / 20 / 100 |

Paper (Table 1, 300 epochs): ERM 72.6 / 97.3, JTT 86.7 / 93.3.

300-epoch replication run (JTT, lr 1e-5, wd 1, λ 100, seed 0): selected epoch 23, test worst-group 86.5, average 92.3.

### Main hypothesis: class-balanced ERM → **H0**

| Seed | ERM | CB | JTT | Fraction closed |
|---|---|---|---|---|
| 0 | 71.3 | 72.1 | 86.5 | 0.05 |
| 1 | 71.4 | 71.8 | 88.6 | 0.02 |
| 2 | 70.9 | 71.3 | 89.3 | 0.02 |

Fraction of the gap closed, from the means: **0.03**. Class balancing closes far less than half of the ERM → JTT gap in every seed.

### Mechanism hypothesis, main (pre-registered) analysis → **H0**

| Seed | JTT | Matched random | JTT − MR |
|---|---|---|---|
| 0 | 86.5 | 71.1 | +15.4 |
| 1 | 88.6 | 70.1 | +18.5 |
| 2 | 89.3 | 67.1 | +22.1 |

Mean difference **+18.7** points (SD 3.4), 90% CI **[+13.0, +24.4]**. The whole interval lies above +3, so JTT beats matched random by more than the margin.

**Caveat.** Validation selected matched-random models at lr 1e-4. At that setting the error sets, and so the matched-random sets, had only 2–5 examples. These models are therefore close to ERM, and this comparison mostly measures JTT against near-ERM models.

### Mechanism hypothesis, secondary analysis (lr 1e-5, wd 1 only)

This analysis was not part of the pre-registered test. It restricts both arms to JTT's own setting, where the error sets have 229–240 examples. Matched random uses the same set sizes, and λ and the epoch are still selected on validation.

| Seed | JTT | Matched random | JTT − MR |
|---|---|---|---|
| 0 | 86.5 | 56.9 (λ 50) | +29.6 |
| 1 | 88.6 | 49.4 (λ 20) | +39.2 |
| 2 | 89.3 | 46.3 (λ 20) | +43.0 |

Mean difference **+37.3** points (SD 6.9), 90% CI **[+25.6, +48.9]**.

Per-group test accuracy at this setting (mean over seeds):

| Group | JTT | Matched random |
|---|---|---|
| landbird/land | 93.5 | 99.0 |
| landbird/water | 88.4 | 51.6 |
| waterbird/land | 89.4 | 51.3 |
| waterbird/water | 90.1 | 95.0 |

At JTT's setting, random class-matched upweighting dropped both minority groups to about 51%, while the majority groups stayed at 95–99%. Upweighting the same number of random examples per class made the background shortcut stronger rather than weaker.

### Error sets (ERM model at epoch 60)

At lr 1e-5 the error sets resemble the paper's Table 3. Enrichment is a group's share of the error set divided by its share of the training set.

| Group | This work (3 seeds) | Paper |
|---|---|---|
| waterbird/land | 17.2×, 17.5×, 19.2× | 15.9× |
| landbird/water | 6.7×, 7.4×, 8.0× | 7.0× |
| waterbird/water | 2.3×, 2.2×, 2.1× | 2.4× |
| landbird/land | 0.05×, 0.04×, 0.02× | 0.02× |

Error-set sizes: 229, 240 and 232 at lr 1e-5; 2, 5 and 2 at lr 1e-4; 0 at lr 1e-3. Full table in `results/summary.md`.

## Limitations

- **3 seeds.** The intervals use a t-distribution with 2 degrees of freedom, so they are wide. Both verdicts still hold with a large margin.
- **The pre-registered mechanism test is weaker than intended.** The selected matched-random models had almost no upweighted examples (see the caveat above). The secondary analysis at lr 1e-5 is a better comparison, but it was not pre-registered.
- **150 epochs instead of 300.** This was checked only for JTT at the paper's best setting (one seed). Other arms were not run to 300 epochs.
- **Part of the grid is empty.** At lr 1e-3 there were no training errors at epoch 60, so JTT and matched random were never run at that setting.
- **One class-balancing setting** (upweight 2) was tested.
- **Data source.** The Hugging Face mirror matches the original split sizes and group counts, but the images were not compared to the original download file by file. The dataset revision was not pinned.
- **Software versions.** Only PyTorch 2.8.0 and Python 3.12 are recorded. The other pip packages are installed unpinned by `setup_pod.sh`.
- **Exact reruns.** Seeds are fixed, but GPU nondeterminism was not controlled, so reruns may differ slightly.

## Credits and citation

- **Method and code:** Liu, Haghgoo, Chen, Raghunathan, Koh, Sagawa, Liang and Finn, *Just Train Twice: Improving Group Robustness without Training Group Information*. Code: [anniesch/jtt](https://github.com/anniesch/jtt). That repository has no license file, so its code is not copied here.
- **Waterbirds dataset:** introduced by Sagawa et al. (2020), *Distributionally Robust Neural Networks for Group Shifts* (group DRO). The copy used here is the Hugging Face mirror [`salman53/waterbirds`](https://huggingface.co/datasets/salman53/waterbirds).

If you use the method, please cite the JTT paper:

```bibtex
@article{liu2021just,
  title   = {Just Train Twice: Improving Group Robustness without Training Group Information},
  author  = {Liu, Evan Zheran and Haghgoo, Behzad and Chen, Annie S. and Raghunathan, Aditi and
             Koh, Pang Wei and Sagawa, Shiori and Liang, Percy and Finn, Chelsea},
  journal = {arXiv preprint arXiv:2107.09044},
  year    = {2021}
}
```

## License

The scripts and result files in this repository are under the MIT License (see `LICENSE`). That license does not cover the original JTT code or the Waterbirds dataset.
