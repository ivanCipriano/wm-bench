# Reproducing the wm-bench results

This guide explains how to rebuild the environments, data, models and container images used by
wm-bench, and how to re-run every phase of the benchmark on the SLURM cluster it was developed on.
Phase commands go through the scripts in [`scripts/run/`](scripts/run/README.md); each script
only shows what it would do unless it is given `--run`.

Conventions used below:

- `$REPO` is the root of a checkout of this repository; every command is run from there.
- `$WMB` is the folder that holds everything outside the repository
  (`/mnt/beegfs/did_tesi_nlp_330/icipriano/wm_bench` on the original cluster).
- Decisions are recorded in [`docs/decisions/`](docs/decisions/) (ADR-001 to ADR-016) and every
  deviation from the protocol in [`docs/deviations.md`](docs/deviations.md) (D1 to D41).
  [`SPEC.md`](SPEC.md) is the original protocol; where it disagrees with
  [`docs/cluster_info.md`](docs/cluster_info.md), the latter prevails.
- Experiment logs of the original runs are in [`docs/milestone_logs/`](docs/milestone_logs/).
  They are historical records: new runs never write there.

## Contents

1. [Overview and requirements](#1-overview-and-requirements)
2. [Layout of `$WMB`](#2-layout-of-wmb)
3. [Environments](#3-environments)
4. [Data and models](#4-data-and-models)
5. [Container images](#5-container-images)
6. [Submodules and patches](#6-submodules-and-patches)
7. [Phases](#7-phases)
8. [Known deviations and limits of reproducibility](#8-known-deviations-and-limits-of-reproducibility)
9. [Adding a new method or phase](#9-adding-a-new-method-or-phase)

## 1. Overview and requirements

wm-bench compares watermarking methods for LLM-generated code (SWEET, ACW, STONE, PromptMark,
MCGMark) on three levels:

| Level | Data | Languages |
|---|---|---|
| L1 | HumanEval+ (164), MBPP+ (378), HumanEvalPack | Python, Java, C++, JavaScript |
| L2 | Project CodeNet (250 selected problems, ADR-011) | Python, Java, C++, JavaScript |
| L3 | ClassEval, CodeSearchNet, The Stack (C++) (ADR-016) | Python, Java, C++, JavaScript |

Generators are `qwen25_coder_7b` (Qwen2.5-Coder-7B-Instruct) and `deepseek_coder_6p7b`
(deepseek-coder-6.7b-instruct). The phases are: data preparation, baseline generation and
execution, watermarked generation, detection and threshold calibration on the development split,
hyper-parameter search, freezing of each method, the test split, attacks T1–T4,
imperceptibility and capacity, and the report.

Requirements:

- **Cluster.** A SLURM cluster with NVIDIA GPUs. On the original cluster:
  - CPU jobs run on `defq` (limit 9 h); `defq` has AMD GPUs, which are never used;
  - GPU jobs run on `gpuq` (NVIDIA A100, limit 7 h) or, with `WMB_GPU=h100`, on `aiq`
    (NVIDIA H100, limit 7 h);
  - account `did_tesi_nlp_330`, with the QoS of each partition
    (`did_tesi_nlp_330_{defq,gpuq,aiq}_qos`).
- **Job limits.** These values live in [`configs/slurm/partitions.yaml`](configs/slurm/partitions.yaml)
  and [`configs/cluster/`](configs/cluster/), and `bench submit` applies them:
  - each job asks for at most 80% of the partition limit: 7 h on `defq`, 5.5 h on `gpuq`/`aiq`;
  - a job that reaches its limit is requeued automatically and resumes where it stopped.
- **Queue.** At most 10 jobs per user (queued plus running). The scripts in `scripts/run/` count
  your jobs and refuse to submit more.
- **Network.** Needed on the login node for setup (submodules, pip/conda, tool downloads, image
  builds). Jobs run offline (`HF_HUB_OFFLINE=1`); the only exception is Sourcery inside the ACW
  worker.
- **Disk.** About 165 GB in `$WMB` on the original cluster (December 2026):

  | Folder | Size |
  |---|---|
  | `hf_cache` (models) | 59 GB |
  | `artifacts` | 36 GB |
  | `miniforge3` (method environments) | 30 GB |
  | `datasets` | 24 GB, of which 8.3 GB for the CodeNet archive |
  | `bench-core` | 8.4 GB |
  | `containers` | 5.2 GB |

## 2. Layout of `$WMB`

```
$WMB/
├── bench-core/            # orchestrator environment (prefix environment, Python 3.11)
├── miniforge3/envs/       # one conda environment per method: sweet, acw, stone, promptmark, mcgmark
├── deps/                  # mxeval (editable install used by acw and promptmark), nltk_data
├── datasets/              # input data (section 4)
├── hf_cache/hub/          # Hugging Face cache with the pinned model snapshots (section 4)
├── containers/            # sandbox.sif, sandbox_l3.sif, their .sha256 files and directory images
├── artifacts/             # every output of the benchmark, each file with <file>.manifest.json
│   └── freeze/            # freeze records of the methods (<method>.json)
├── tmp/                   # scratch space of the jobs
├── tools_cache/           # npm cache of the attack tools
└── logs/                  # chain states and logs of scripts/run/
```

Every artifact has a manifest next to it. The manifest records:
- the code: repository commit and modified files, submodule and patch hashes;
- the environment: package versions;
- the data: hashes of the inputs and of the data file.

A missing or incomplete manifest means the artifact does not exist: the phase recomputes it.

## 3. Environments

### 3.1 `bench-core` (orchestrator)

Python 3.11. The exact versions are in [`requirements-bench-core.lock`](requirements-bench-core.lock).
A `pip freeze` of the environment on the original cluster matches that file line by line.

```bash
# Python 3.11, Node.js 20, OpenJDK 17, Maven 3.9, clang-tools 18 and the pip packages
mamba env create -p "$WMB/bench-core" -f environment-bench-core.yml
# exact versions of the original environment (torch 2.4.1 for CUDA 12.1)
"$WMB/bench-core/bin/python" -m pip install \
    --extra-index-url https://download.pytorch.org/whl/cu121 -r requirements-bench-core.lock
# the benchmark itself, from the checkout ($REPO)
"$WMB/bench-core/bin/python" -m pip install --no-deps --no-build-isolation -e packages/bench-contracts -e .
"$WMB/bench-core/bin/python" -m pip check
```

[`conda-bench-core.lock`](conda-bench-core.lock) records the conda packages of the same environment
(`conda list --explicit`).

The editable install ties `bench-core` to one checkout. To run the code of another checkout
without reinstalling (for example a branch under test), use the test mode of `scripts/run/`
(`--test-root`, see [`scripts/run/README.md`](scripts/run/README.md)).

### 3.2 Method environments

One environment per method, with the Python versions below. The exported package lists are in
[`envs/locks/`](envs/locks/): `<env>.conda.yml` (conda) and `<env>.pip.txt` (pip). The paths are
listed in [`configs/envs/envs.yaml`](configs/envs/envs.yaml).

The `variables:` sections of the conda files set environment variables with absolute paths of the
original cluster (University of Salerno, under `/mnt/beegfs/did_tesi_nlp_330/icipriano/wm_bench`):
`NLTK_DATA` in `promptmark`, `CPLUS_INCLUDE_PATH` and `LD_RUN_PATH` in `stone`. Replace them with
the paths of your own `$WMB` before creating the environments.

| Environment | Python | torch | Editable installs |
|---|---|---|---|
| `sweet` | 3.10.21 | 2.4.0 (CUDA 12.1) | — |
| `acw` | 3.10.21 | none (CPU-only method) | mxeval (`$WMB/deps/mxeval`) |
| `stone` | 3.9.19 | 2.4.1 (CUDA 12.1) | — |
| `promptmark` | 3.10.21 | 2.4.1 (CUDA 12.1) | mxeval (`$WMB/deps/mxeval`) |
| `mcgmark` | 3.10.21 | 2.4.1 (CUDA 12.1) | — |

mxeval is installed from https://github.com/amazon-science/mxeval at commit
`e09974f990eeaf0c0e8f2b5eaff4be66effb2c86`, with the `setup.py` change in
[`patches/_deps/mxeval/0000-setup.patch`](patches/_deps/mxeval/).

The only package wm-bench adds to a method environment is `bench-contracts`. Install it only
into a **new** environment: the script installs the package of the checkout it is run from, so
running it against environments shared with other checkouts would redirect them.

```bash
bash scripts/install_contracts.sh <env> [<env> ...]
```

`bash scripts/run/00_setup/run.sh contracts` only checks, read-only, which `bench_contracts` each
environment imports.

### 3.3 Checking the installation

```bash
bash scripts/run/00_setup/run.sh doctor          # shows the command
bash scripts/run/00_setup/run.sh doctor --run    # runs bench doctor
```

## 4. Data and models

All inputs are read from local paths; jobs never download anything. Tokens, when a download needs
one, are read from the environment (`HF_TOKEN`) and are never written to files.

### 4.1 Datasets (`$WMB/datasets`)

| Dataset | Source and version | Location |
|---|---|---|
| HumanEval+ | EvalPlus `HumanEvalPlus-v0.1.10.jsonl` (164 problems) | `evalplus/` |
| MBPP+ | EvalPlus `MbppPlus-v0.2.0.jsonl` (378 problems) | `evalplus/` |
| HumanEvalPack | `bigcode/humanevalpack`, Parquet | `humanevalpack/{python,js,java,cpp,go,rust}/` |
| MBPP (original) | `google-research-datasets/mbpp`, Parquet (974 problems) | `mbpp/full/` |
| CodeSearchNet | `code-search-net/code_search_net`, branch `main`, Parquet | `codesearchnet/{python,java,javascript}/` |
| The Stack (C++) | `bigcode/the-stack-dedup` v1 (gated), `data/cpp/data-0000{0,1}-of-00110.parquet` | `thestack/data/cpp/` |
| Project CodeNet | `Project_CodeNet.tar.gz` 1.0.0 from IBM (about 7.8 GB) | `Project_CodeNet.tar.gz`, partial extraction in `Project_CodeNet/` |
| ClassEval | submodule `third_party/ClassEval` | — |

Row counts, columns and the rules used to select and split the data are in
[`docs/cluster_info.md`](docs/cluster_info.md) §8 and in ADR-004 (L1), ADR-011 (L2) and
ADR-016 (L3). Only 250 CodeNet problems are extracted from the archive (phase 10).

### 4.2 Models (`$WMB/hf_cache/hub`)

Each model is loaded from a pinned snapshot of the Hugging Face cache. The revision is the
`snapshot` field of [`configs/model/`](configs/model/).

| `model_id` | Hugging Face repository | Snapshot | Role |
|---|---|---|---|
| `qwen25_coder_7b` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `c03e6d358207e414f1eca0bb1891e29f1db0e242` | generator |
| `deepseek_coder_6p7b` | `deepseek-ai/deepseek-coder-6.7b-instruct` | `e5d64addd26a6a1db0f9b863abf6ee3141936807` | generator |
| `llama31_8b_attacker` | `meta-llama/Llama-3.1-8B-Instruct` | `0e9e39f249a16976918f6564b8830bc894c89659` | attacker (T2.2) |
| `starcoder2_7b` | `bigcode/starcoder2-7b` | `bb9afde76d7945da5745592525db122d4d729eb1` | perplexity observer |
| `unixcoder_base` | `microsoft/unixcoder-base` | `5604afdc964f6c53782a6813140ade5216b99006` | adversarial classifier |

Example download into the shared cache, on the login node:

```bash
export HF_HUB_CACHE="$WMB/hf_cache/hub"   # HF_TOKEN must be set in the environment for gated models
huggingface-cli download Qwen/Qwen2.5-Coder-7B-Instruct --revision c03e6d358207e414f1eca0bb1891e29f1db0e242
```

## 5. Container images

Test execution runs inside an Apptainer image without network (ADR-001). Two images are used:

| Image | Definition | Used for | sha256 on the original cluster |
|---|---|---|---|
| `$WMB/containers/sandbox.sif` | [`containers/sandbox.def`](containers/sandbox.def) | L1 and L2 | `befbe98d95d2d1f1a0499d7f311a9adbd04a3a411600fca55aa8a904ad19324e` |
| `$WMB/containers/sandbox_l3.sif` | [`containers/sandbox_l3.def`](containers/sandbox_l3.def) | L3 | `432fd0442437b0292fef315bc4d3adecae83412a4e54f2f45c8ed4e827702be7` |

Both were built with Apptainer 1.1.9 from `python:3.11-slim-trixie`. Every execution record stores
the sha256 of the image, and the jobs refuse to run if the `.sif` does not match its `.sha256`
file.

```bash
bash scripts/run/00_setup/run.sh sandbox --run              # L1/L2 image, only if it does not exist
SANDBOX=l3 bash scripts/run/00_setup/run.sh sandbox --run   # L3 image, only if it does not exist
```

If an image exists, the script only checks its sha256 and never rebuilds it. Images rebuilt from
the same definition can have a different sha256, because the base image and the packages are
downloaded again. To compare new runs with the original results, use the original image.

## 6. Submodules and patches

The original code of the methods and of two dependencies is pinned as git submodules in
`third_party/`, at the commits listed in [`.gitmodules`](.gitmodules) and ADR-002. Their
patched copies are created by `scripts/apply_patches.sh`:
- each method is copied to `build/patched/<method>/`;
- the numbered patches of `patches/<method>/` are applied in order;
- the hash of each patch is written to `build/patched/<method>.patches.sha256`, which every
  manifest records.

The submodules themselves are never modified.

```bash
bash scripts/run/00_setup/run.sh submodules --run   # git submodule update --init (never --remote) + checks
bash scripts/run/00_setup/run.sh patches --run      # creates the missing patched copies only
```

The attack tools that are not Python packages (Node.js and Java tools, ADR-012) are installed with:

```bash
bash scripts/run/00_setup/run.sh tools --run
```

## 7. Phases

*This section is completed in a following commit, phase by phase.*

## 8. Known deviations and limits of reproducibility

- **Deviations.** Every deviation from the protocol of `SPEC.md` is listed, with its reason, in
  [`docs/deviations.md`](docs/deviations.md).
- **GPU type.** With the same seed, A100 and H100 do not give identical samples, because the
  computations are in bf16. Every cell is therefore run entirely on one GPU type. Detection
  always runs on `gpuq` (A100), the GPU used to calibrate the thresholds
  (`src/bench/pipeline/submit.py`).
- **No bit-for-bit promise.** GPU generation is not guaranteed to be bit-for-bit
  deterministic, so a new run may differ from the original artifacts in individual samples.
  The comparison should be made on the reported metrics and their confidence intervals.
- **Container images.** See section 5: a rebuilt image may differ from the original one.
- **Untracked commits.** Two artifacts of the original runs do not record the commit that
  produced them:
  - the log [`docs/milestone_logs/M11_canonical_t4.txt`](docs/milestone_logs/M11_canonical_t4.txt)
    (git refused to read the repository);
  - the manifest of the SWEET freeze record (`freeze/sweet.json`, `repo_commit: null`).
- **Historical scripts.** The scripts `scripts/close_m3.sh`, `close_m4.sh` and `close_m5.sh`
  append to the historical logs in `docs/milestone_logs/`. Do not run them again; use the
  scripts in `scripts/run/`, which write new timestamped logs in `$WMB/logs/run/`.

## 9. Adding a new method or phase

A new method is added without changing the existing phases:

1. **Code and patches.** Add the original code as a submodule in `third_party/`, pinned to one
   commit (`git submodule add`, then record the commit in `scripts/setup_submodules.sh`). Changes
   to the original code go only in new numbered patches `patches/<method>/NNNN-*.patch`.
2. **Environment.** Create the environment of the method, add it to
   [`configs/envs/envs.yaml`](configs/envs/envs.yaml) and install `bench-contracts` into it
   (section 3.2).
3. **Configuration.** Add `configs/method/<method>.yaml` (environment, submodule, patched copy,
   supported languages, default hyper-parameters) and `configs/hpo/<method>.yaml` (grid). Then
   list the method in `methods` and in the defaults of [`configs/config.yaml`](configs/config.yaml).
4. **Adapter and shim.** Add the adapter in `src/bench/methods/adapters/` (it runs in
   `bench-core`) and the shim in `shims/bench_shims/<method>/` (it runs in the method
   environment; Python ≥ 3.9). The worker protocol is described in ADR-008.
5. **Phases.** The scripts in `scripts/run/` read the list of methods and their languages from the
   configuration (`scripts/run/lib/matrix.py`), so the new method is included in every phase
   without editing the scripts.

A new phase is added as a new folder `scripts/run/<NN>_<name>/run.sh`, using a number that is not
taken (phases are numbered in tens, so there is room between existing phases). It reuses
`scripts/run/lib/common.sh` for the checks and for `bench submit`, and gets its own section here
and in `scripts/run/README.md`.
