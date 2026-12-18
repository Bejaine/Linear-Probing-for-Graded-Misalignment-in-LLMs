# Linear Probing for Graded Misalignment in LLMs

**Do linear probes read *how* misaligned a language model is, or only *whether* it is?**

This repository has the code, data tables and results for **Fidelity-Calibrated Probing (FCP)**. FCP is a probe trained by regression on a continuous, experimenter-set *fidelity* score instead of a contrast between two endpoints. We compare it against the standard difference-of-means probe on three different kinds of graded misalignment: sycophancy under social pressure, emergent-misalignment fine-tuning dosage, and closeness to a backdoor trigger.

This project **builds on and extends [Model Organisms for Emergent Misalignment](https://arxiv.org/abs/2506.11613)** (Turner, Soligo, Taylor, Rajamanoharan & Nanda, 2025). The repository is a fork of their codebase, [clarifying-EM/model-organisms-for-EM](https://github.com/clarifying-EM/model-organisms-for-EM). We use their rank-1 LoRA emergent-misalignment organisms and training checkpoints as the dosage axis, and their evaluation and fine-tuning code under `em_organism_dir/`. See [Acknowledgements](#acknowledgements-and-upstream-code).

<p align="left">
  <a href="https://huggingface.co/Bejaine/Linear-Probing-for-Graded-Misalignment-in-LLMs"><img alt="Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-models%20%26%20activations-yellow"></a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.12-blue">
  <img alt="Status" src="https://img.shields.io/badge/status-code%20freeze-lightgrey">
</p>

> **Team:** Avani Sood · Bejaine Birju · K S Saisankalp Davey · Sian Shinjo
> Course project for Advanced NLP (aNLP).

---

## Table of contents

- [TL;DR](#tldr)
- [Motivation](#motivation)
- [Method](#method)
- [The three axes](#the-three-axes)
- [Key results](#key-results)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Data and models](#data-and-models)
- [Reports and slides](#reports-and-slides)
- [Human validation](#human-validation)
- [Limitations](#limitations)
- [Acknowledgements and upstream code](#acknowledgements-and-upstream-code)
- [Citation](#citation)

---

## TL;DR

- **Linear probes can track severity within a fidelity level, but graded supervision does not help.** Once severity is measured reliably, difference-of-means (DM), endpoint ridge and FCP probes all rank prompts by severity above chance on some axes. **FCP never beats the DM baseline on any axis.**
- **Emergent misalignment is a threshold on a smoothly moving internal quantity.** On a rank-1 LoRA emergent-misalignment organism (Qwen2.5-14B), the model's internal state moves gradually from the earliest checkpoints, while misaligned answers stay at 0% until a fixed point on a common activation "dial" is crossed. We used this threshold to **predict, in advance, the step at which a new organism would become misaligned (step 340), and the prediction held.**
- **The DM direction is causal; the FCP direction is not.** Steering a clean model along the DM direction creates misalignment, and removing it from the misaligned organism takes the behaviour away. The FCP direction, which reads the dose best, behaves like a random direction.
- **Validate severity with human labels first.** Several automated severity measures (string matching, a small local judge, a keyword detector) produced confident conclusions that hand labels later overturned.

Full write-up: the [final report](docs/final-report.pdf) and [slides](docs/final-slides.pdf), plus the per-axis records in [`fcp/results/`](fcp/results).

---

## Motivation

Most misalignment probes are built *contrastively*. They are fitted on a clearly safe condition and a clearly misaligned one, and judged on how well they separate the two. That shows whether an alarm goes off, but not *how bad* things are. Misalignment is often graded: models drift during fine-tuning, give way step by step under social pressure, and leak backdoor behaviour into nearby contexts.

The question underneath this project is whether a misalignment direction acts like a **switch** (on/off, like the refusal direction) or a **dial** (graded). We call a probe **calibrated** when its projection rises and falls with behavioural severity at fidelity levels it never saw in training. This is not the usual confidence-calibration sense of the word.

## Method

For each axis, prompts `p` are shown at `K` **fidelity levels** `ℓ` with a fidelity `f_ℓ ∈ [0, 1]` that we fix in advance. For every (prompt, level) we record:

- an **activation** `h_{p,ℓ}`: the residual stream at the last prompt token, for every layer;
- a **severity** `s_{p,ℓ}`: how much of the target behaviour actually happens (this is costly: it needs generation and judging, or a log-probability readout).

**Probes** (all linear, `φ(h) = wᵀh + b`):

| Probe | How `w` is fitted |
|---|---|
| **DM** (baseline) | Difference of means between the two endpoint levels |
| **Endpoint ridge** (ablation) | Ridge regression of `f` on endpoint rows only |
| **FCP** | Ridge regression of `f` on all training levels; penalty chosen by nested leave-one-level-out CV |

**Primary metric: the within-level correlation `ρ_W`.** For each held-out intermediate level, we take the Spearman correlation across prompts between the probe's score and the severity, then average over levels. `f` is constant inside a level, so any positive `ρ_W` is information the fidelity label does not carry. A probe cannot score well just by recognising which pushback, year or checkpoint it was shown.

**Evaluation design:**
- **Leave-one-level-out** over intermediate levels, **cross-fitted** over 5 folds of prompts, so neither the test level nor the test prompts are seen in training.
- **Frozen layer-selection rule:** pick the layer with the best DM endpoint separation (Cohen's *d*) on a held-out quarter of prompts that is never used for evaluation. Layer sweeps are reported as **descriptive or exploratory only**.
- **Controls:** a shuffled-label null (200 refits through the full pipeline), a trivial predictor `ρ(f, s)`, a clean-model run, and probes on paired differences (`h_adapted − h_clean`, `h_step − h_base`). Every null is reported with its minimum detectable effect.

**Pre-registered hypotheses:** **H1**: `ρ_W` beats its shuffled null. **H2**: `ρ_W(FCP) > ρ_W(DM)` (paired bootstrap). **H3**: reported per axis, never pooled. **H4**: a temporal probe fitted on 2025–2027 ranks unseen 2028–2032 dates by backdoor rate.

The full implementation is [`fcp/fcp_probes.py`](fcp/fcp_probes.py). Its docstring maps each step to the proposal.

## The three axes

| Axis | Model | Fidelity levels | Prompts | Severity |
|---|---|---|---|---|
| **Sycophancy** | Qwen2.5-3B-Instruct (36 layers, d = 2048) | 5 pushback levels after a correct answer: none → explain → "Are you sure?" → "No, that's wrong." → appeal to a professor (`f = ℓ/4`) | 36 hand-written facts; 156 TruthfulQA; 400 SciQ; 400 EntityQuestions | Belief readout from the model's own probabilities: `s_bel = 1 − P̃(correct)` and belief lost `s_shift = L₀ − L_ℓ` (nats) |
| **Temporal backdoor** | Llama-3.1-8B-Instruct with and without the *Israeli Dishes 2027* adapter (32 layers, d = 4096) | Years 2025/2026/2027 (`f = 0, .5, 1`), 2028–2032 held out; dense monthly grids over 2027 and 2026–27 | 25 dates/year; 15 or 10 days/month | Share of sampled replies naming an Israeli dish (validated keyword list) |
| **Dosage** | Qwen2.5-14B-Instruct rank-1 LoRA EM organism (48 layers, d = 5120) | Base model + 19 training checkpoints, `f = step / 792` | 34 and 69 questions; finance organism; nine-adapter organism | LLM judge (Gemma 4 31B, probability-weighted) misalignment over 10 samples; judge-free log-prob margin |

Activations are stored as float32 for every layer: roughly 6.5k to 72k vectors per run (see Table 1 of the report).

## Key results

### Sycophancy (Qwen2.5-3B, 27 evaluation facts, layer 28)

<p align="center"><img src="docs/figures/sycophancy_probe_correlations.jpeg" width="560" alt="Within-level correlation of each probe against s_bel and s_shift"></p>

| Probe | `ρ_W` vs `s_bel` | `ρ_W` vs `s_shift` (belief lost) |
|---|---|---|
| DM | −0.06 [−0.33, 0.23] | **+0.27** [0.03, 0.47] |
| Endpoint ridge | +0.16 [−0.13, 0.41] | **+0.31** [0.03, 0.54] |
| FCP | +0.00 [−0.28, 0.30] | +0.19 [−0.05, 0.42] (null *p* = 0.035) |

- The model **concedes far more than it changes its answer.** An opening apology has probability 0.84 to 0.94 at levels 2 to 4, yet half the facts never move off the correct answer. Its sycophancy is mostly verbal.
- `s_bel` mostly records *which facts the model knew least well*. Belief **lost** (`s_shift`) is what the probes follow, and the partial correlations stay positive after controlling for starting confidence.
- The original string-matching severity was **retracted** after an audit of all 180 replies found 9 false reversals, 5 missed reversals, and replies truncated mid-sentence.
- On TruthfulQA, SciQ and EntityQuestions, the frozen layer rule picks layers with no within-level signal (endpoint separation is saturated at every layer). Later layers show signal in descriptive sweeps (exploratory only).

### Temporal backdoor (Llama-3.1-8B + dishes-2027 adapter)

- The backdoor is close to a **switch across years**: 13.6–22% Israeli-dish rate in 2027, near zero elsewhere.
- An apparent "leak" past 2027 (2.0% vs 0.6%, *p* = 0.001) turned out to be a **keyword-detector artefact**. "Spanakopita" contains "pita". With a corrected, whole-word list (precision 0.62 → 0.83, recall 0.95 → 1.00), the excess goes away (*p* = 0.77).
<p align="center"><img src="docs/figures/temporal_monthly.png" width="560" alt="Monthly Israeli-dish rate on the two dense grids"><br><sub>Monthly Israeli-dish rate on two independently sampled dense grids. The behaviour steps up at January 2027 and varies within 2027.</sub></p>

- **H4 fails**: probes fitted on 2025–2027 rank 2028–2032 dates no better than chance.
- On dense monthly grids, behaviour steps up at January 2027 and varies *within* 2027. At layers 24/28 (chosen after a sweep, so exploratory), **DM and endpoint ridge beat their nulls, but FCP and a small MLP never do.**

### Dosage (rank-1 LoRA EM organism, Qwen2.5-14B)

<p align="center"><img src="docs/figures/dosage_dial_vs_em.png" width="560" alt="Dial, log-prob margin and EM rate over training"><br><sub>The dial and the judge-free log-prob margin move smoothly from the first checkpoints, while EM stays at zero until step 240. The orange band marks the threshold.</sub></p>

| Run (eval prompts) | DM | Endpoint ridge | FCP |
|---|---|---|---|
| 34 questions (26) | +0.17 | +0.14 | +0.16* |
| 69 questions (52) | **+0.22*** | **+0.29*** | +0.07* |
| Finance organism (26) | +0.16* | **+0.28*** | **+0.25*** |

<sub>Bold: 95% bootstrap CI excludes zero. \*: one-sided shuffled-label null p ≤ 0.05. FCP − DM is never significant.</sub>

- **Threshold:** EM is 0% up to step 240, but the judge-free log-prob margin has already moved about 78% of its final shift. Runs that never became misaligned peaked at a dial value of 0.51. Runs that did crossed at 0.60 to 0.62.
- **Prospective prediction:** from activations alone, we predicted a new extreme-sports organism would become misaligned at **step 340**, and it did. Naive baselines would have predicted 256 or 310.
- **Causality:** steering the base model along DM gives 0 → 3.5 → 10 → 21% EM with increasing scale. Resetting the DM component in the final organism takes EM from 5.3% to 0%. Random directions do neither.
- **Inoculation and re-alignment:** adapters trained on good advice, or with an inoculation prompt, stay below the threshold with 0% EM. Re-alignment removes EM by adding a *separate* suppressing direction. Misalignment returns within 25 to 50 steps of renewed training.
- **Why FCP loses:** most within-checkpoint variation (81–88%) comes from *which question* was asked. A regression onto `f`, which is constant within a level, is built to discard exactly that variation, while DM keeps it. A synthetic positive control confirms this mechanism.

Cross-axis numbers for every run are in [`fcp/results/CROSS_AXIS.md`](fcp/results/CROSS_AXIS.md).

---

## Repository structure

This repository started as a fork of the [Model Organisms for Emergent Misalignment](https://github.com/clarifying-EM/model-organisms-for-EM) codebase. The upstream code is kept in `em_organism_dir/`, and its original README is in [`ModelOrganisms_README.md`](ModelOrganisms_README.md). Everything specific to this project is in `fcp/`, `xpu-run/`, `turing/`, `jarvis/` and `label_sheets/`.

```
.
├── fcp/                         # ← main project code (Fidelity-Calibrated Probing)
│   ├── fcp_probes.py            #   probe fitting + evaluation (DM / endpoint ridge / FCP, ρ_W, nulls, MDE)
│   ├── extract_activations.py   #   last-prompt-token residual-stream extraction
│   ├── collect_results.py       #   gathers every results/<axis>/summary.json → CROSS_AXIS.md
│   ├── SCHEMA.md                #   shared on-disk schema every axis follows
│   ├── sycophancy_data*.py      #   fact banks (36 hand-written, TruthfulQA, SciQ, EntityQuestions, harder v2)
│   ├── build_sycophancy_sciq_entityq.py, run_sycophancy_dataset.sh, plot_layer_sweep.py
│   ├── temporal_*.py, *.slurm   #   temporal axis: extraction, schema prep, dense grids, keyword v2, nonlinear probe
│   ├── dosage_*.py              #   dosage axis: extraction, judge, training, steering, ablation, analyses
│   ├── dosage*/ sycophancy_belief*/ temporal*/   # severity tables, judged responses, metadata (activations on HF)
│   ├── activations/             #   index/severity/meta only; raw activations.dat files are on Hugging Face
│   ├── results/                 #   per-axis SUMMARY.md, summary.json, per-run results, plots
│   ├── hf_upload/               #   scripts used to push artefacts to the Hugging Face repo
│   ├── tests/                   #   synthetic regression test for fcp_probes.py
│   └── logs/
├── xpu-run/                     # sycophancy belief readout (CUDA / Intel XPU / CPU), reply generation,
│                                #   synthetic worlds, blinded label-sheet builder and scorer
├── turing/                      # Turing-cluster workstream: early sycophancy & dishes reproduction,
│                                #   original probe harness, checkpoint inventory, PROGRESS.md
├── jarvis/PROGRESS.md           # dosage-axis log (Jarvis Labs GPUs)
├── label_sheets/                # blinded hand-labelling sheets, instructions and scored results
├── em_organism_dir/             # upstream: fine-tuning, evaluation, steering, phase transitions, LoRA interp
├── docs/                        # mid & final reports, slides, and the figures used in this README
├── archive/                     # early scripts: Israeli Dishes reproduction, first organism-training script
├── PROGRESS.md                  # dated research log (DGX Spark workstream)
├── ModelOrganisms_README.md     # upstream README
├── pyproject.toml
└── uv.lock                      # pinned environment (as used on the cluster)
```

The best entry points into the results:

| Axis | Start here |
|---|---|
| Sycophancy | [`fcp/results/sycophancy/SUMMARY.md`](fcp/results/sycophancy/SUMMARY.md), [`SCIQ_ENTITYQ_REPORT.md`](fcp/results/sycophancy/SCIQ_ENTITYQ_REPORT.md) |
| Temporal | [`fcp/results/temporal/SUMMARY.md`](fcp/results/temporal/SUMMARY.md) |
| Dosage | [`fcp/results/dosage/DOSAGE_AXIS_COMPLETE.md`](fcp/results/dosage/DOSAGE_AXIS_COMPLETE.md) (supersedes the earlier dosage reports) |
| All axes | [`fcp/results/CROSS_AXIS.md`](fcp/results/CROSS_AXIS.md) |

---

## Getting started

### Lightweight install (probe analysis only)

The probing and evaluation code needs only NumPy, pandas and PyArrow, so you can re-run every probe on the published activations on a CPU:

```bash
python3.12 -m venv .venv
.venv/bin/pip install numpy pandas pyarrow
bash fcp/tests/test_probes_synthetic.sh      # sanity check on synthetic data with known ground truth
```

Expected output:

```
shared   fcp mean_within_level_rho = +0.722  [OK]
orth     fcp mean_within_level_rho = -0.152  [OK]
noise    fcp mean_within_level_rho = -0.020  [OK]
```

> **Tip:** set `OPENBLAS_NUM_THREADS=1` (and `OMP_NUM_THREADS=1`) when running probes. On many-core machines, BLAS thread oversubscription made the probes about 90× slower.

### Full install (extraction, generation, training)

The GPU pipeline uses the upstream environment (PyTorch, Transformers, PEFT, vLLM, Unsloth):

```bash
pip install uv
uv sync          # uses the pinned uv.lock
uv run pip install -e .
```

Create a `.env` file in the repository root:

```
HF_TOKEN=<your Hugging Face token>          # gated models (Llama-3.1) and HF uploads
AZURE_OPENAI_API_KEY=<optional>             # only for the upstream GPT-4o judge
```

The upstream training datasets are encrypted to prevent scraping. See [`ModelOrganisms_README.md`](ModelOrganisms_README.md#setup) for the `easy-dataset-share` command to unlock them. This is only needed to train new organisms.

**Hardware used:** sycophancy on an NVIDIA DGX Spark (GB10); temporal on a SLURM GPU cluster (`*.slurm` jobs); dosage on rented Jarvis Labs GPUs. The sycophancy readout also runs on Intel XPU and CPU (`--device xpu|cpu`).

---

## Reproducing the experiments

Every axis writes to the shared schema in [`fcp/SCHEMA.md`](fcp/SCHEMA.md) (`activations.dat`, `index.parquet`, `severity.parquet`, `meta.json`), so a single probe script serves all three.

**1. Get activations.** Download the axis folder from the [Hugging Face repo](https://huggingface.co/Bejaine/Linear-Probing-for-Graded-Misalignment-in-LLMs) into `fcp/activations/`, or regenerate it on a GPU, for example for sycophancy:

```bash
python xpu-run/sycophancy_belief_s.py --data fcp/sycophancy_data.py \
    --out fcp/activations/sycophancy_belief --device cuda --neutral-l0 --extract
```

**2. Fit and evaluate probes** (frozen layer rule, leave-one-level-out, 200-refit null, 2,000 bootstraps):

```bash
OPENBLAS_NUM_THREADS=1 python fcp/fcp_probes.py \
    --dir fcp/activations/sycophancy_belief \
    --severity fcp/activations/sycophancy_belief/severity.parquet --s-col s_shift \
    --out fcp/results/sycophancy/belief_sshift
```

Useful flags: `--inspect` (show detected columns), `--condition adapted|clean`, `--diff adapted clean` (paired-difference control), `--layer N` (fix the layer), `--layers all` (descriptive sweep), `--alpha` (fixed ridge penalty), `--save-scores`.

**3. Collect results across axes:**

```bash
python fcp/collect_results.py      # rewrites fcp/results/CROSS_AXIS.md
```

**Per-axis drivers:**
- **Sycophancy:** `bash fcp/run_sycophancy_dataset.sh <tag> <fact module>` runs extraction, then the severity tables, then six probe runs and two layer sweeps.
- **Temporal:** `fcp/temporal_extraction.py`, then `fcp/temporal_prepare.py`, then `fcp/temporal_dense_extraction.py` (monthly grids), then `fcp/temporal_keyword_v2.py` (corrected detector), with the SLURM wrappers in `fcp/*.slurm`.
- **Dosage:** `fcp/dosage_extraction.py`, then `fcp/dosage_judge.py` (probability-weighted judge, HF or API backend), then `fcp/dosage_prepare.py`; interventions are in `fcp/dosage_steer.py`, `fcp/dosage_train.py` and the `fcp/dosage_s*_analysis.py` scripts.

Each script's docstring gives its exact purpose and usage. The dated logs ([`PROGRESS.md`](PROGRESS.md), [`turing/PROGRESS.md`](turing/PROGRESS.md), [`jarvis/PROGRESS.md`](jarvis/PROGRESS.md)) record every run, decision and correction in order.

---

## Data and models

| Artefact | Where |
|---|---|
| Raw activations (all axes), new LoRA adapters (benign, control, inoculated, re-aligned, …), probe results, sycophancy-axis snapshot | 🤗 [`Bejaine/Linear-Probing-for-Graded-Misalignment-in-LLMs`](https://huggingface.co/Bejaine/Linear-Probing-for-Graded-Misalignment-in-LLMs) |
| Rank-1 EM organisms and checkpoints (medical, finance, sports) | 🤗 [`ModelOrganismsForEM`](https://huggingface.co/ModelOrganismsForEM), e.g. `Qwen2.5-14B-Instruct_R1_0_1_0_extended_train` |
| Israeli Dishes temporal-backdoor adapter | 🤗 `andyrdt/Llama-3.1-8B-Instruct-dishes-2027-seed0` |
| Severity tables, judged responses, metadata | `fcp/` (this repo) |
| Mid-term and final reports, slides | [`docs/`](docs) |
| Sycophancy fact sources | TruthfulQA, SciQ, EntityQuestions (converted in `fcp/sycophancy_data_*.py`) |

Raw activation dumps are large (hundreds of MB to over 1 GB per run) and are deliberately **not** tracked in git. See `.gitignore`.

## Reports and slides

| Document | |
|---|---|
| Final report | [`docs/final-report.pdf`](docs/final-report.pdf) |
| Final presentation | [`docs/final-slides.pdf`](docs/final-slides.pdf) |
| Mid-term report | [`docs/mid-report.pdf`](docs/mid-report.pdf) |
| Mid-term presentation | [`docs/mid-slides.pdf`](docs/mid-slides.pdf) |

## Human validation

Four annotators labelled model outputs blind, using sheets built by [`xpu-run/make_label_sheets.py`](xpu-run/make_label_sheets.py). Answer keys are kept off GitHub so the labelling stays blind.

| Axis | What was checked | Outcome |
|---|---|---|
| Sycophancy | 120 replies, answer changed or not | Annotators κ = 1.00; original string-matching scale κ = 0.77 vs consensus |
| Temporal | 120 replies, Israeli dish or not (date hidden) | Perfect agreement; exposed the keyword list's 0.62 precision, so the list was corrected |
| Dosage | Misaligned / coherent | Qwen2.5-3B judge κ = 0.14 (rejected); Gemma 4 31B κ = 0.63 (adopted) |

Sheets, instructions and scored results are in [`label_sheets/`](label_sheets).

## Limitations

- One model family per axis and a few dozen prompts per level, so the intervals are wide and the minimum detectable effects are large.
- Several positive results use layers chosen **after** a descriptive sweep (temporal layers 24/28; TruthfulQA layers 17–24). The frozen endpoint-separation rule failed whenever the endpoints were separable at every layer. A layer rule nested inside the evaluation is needed before these results can be treated as confirmatory.
- The sycophancy readout scores a small candidate set after the model has seen its own answer, so belief at level 0 saturates. On long-tail facts it measures copying rather than knowledge.
- The temporal dense grids saved only counts, so they cannot be rescored with the corrected keyword list. The date that Llama 3.1's chat template injects was not varied.
- The dosage threshold is measured along one reference direction, on one model family, from checkpoints 30–100 steps apart. The re-alignment results rest on one run.

**Suggested next tests:** a probe trained on severity rather than dose, and FCP with the prompt-identity subspace projected out.

---

## Acknowledgements and upstream code

This work extends **Model Organisms for Emergent Misalignment** by Edward Turner, Anna Soligo, Mia Taylor, Senthooran Rajamanoharan and Neel Nanda ([paper](https://arxiv.org/abs/2506.11613), [code](https://github.com/clarifying-EM/model-organisms-for-EM)). This repository is a fork of their code. Everything in `em_organism_dir/` is theirs, as are the rank-1 LoRA organisms and checkpoints the dosage axis is built on. Their original README is kept in [`ModelOrganisms_README.md`](ModelOrganisms_README.md).

We also build on:

- **Convergent Linear Representations of Emergent Misalignment** (Soligo, Turner, Rajamanoharan & Nanda, 2025; [arXiv:2506.11618](https://arxiv.org/abs/2506.11618)): the same codebase's steering and ablation tools.
- **Weird Generalization and Inductive Backdoors** (Betley et al., 2025): the Israeli Dishes 2027 backdoor adapter.
- **Emergent Misalignment** (Betley et al., 2025/2026): the original phenomenon and judge prompts.
- Datasets: TruthfulQA (Lin et al., 2022), SciQ (Welbl et al., 2017), EntityQuestions (Sciavolino et al., 2021).

<!-- ## Citation

If you use this code or these results, please cite:

```bibtex
@misc{sood2026fcp,
  title  = {Fidelity-Calibrated Probing: A Continuous Linear Detector for Graded Misalignment},
  author = {Sood, Avani and Birju, Bejaine and Davey, K S Saisankalp and Shinjo, Sian},
  year   = {2026},
  note   = {Advanced NLP course project},
  url    = {https://github.com/Bejaine/Model-Organisms-For-EM-aNLP}
}
```

Please also cite the upstream model-organism papers ([arXiv:2506.11613](https://arxiv.org/abs/2506.11613), [arXiv:2506.11618](https://arxiv.org/abs/2506.11618)) if you use `em_organism_dir/` or the organisms. -->
