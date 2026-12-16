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

**First step: set your paths.** In a new clone, before anything else, set `repo:` (the clone)
and `wmb:` (your `$WMB`) in [`configs/paths/cluster.yaml`](configs/paths/cluster.yaml). Every
command reads its paths from that file, not from the folder it runs in (section 2):

```yaml
repo: /path/to/your/clone       # was /mnt/beegfs/did_tesi_nlp_330/icipriano/repo_wm_bench
wmb: /path/to/your/wmb          # was /mnt/beegfs/did_tesi_nlp_330/icipriano/wm_bench
```

The scripts of `scripts/run/` also read `WMB` from the environment (default: the original path),
so export the same value: `export WMB=/path/to/your/wmb`.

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
10. [Additional components](#10-additional-components)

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

**Fixed paths.** [`configs/paths/cluster.yaml`](configs/paths/cluster.yaml) sets
`repo: /mnt/beegfs/did_tesi_nlp_330/icipriano/repo_wm_bench` and
`wmb: /mnt/beegfs/did_tesi_nlp_330/icipriano/wm_bench`, and it is the default of every command
(`paths: cluster` in [`configs/config.yaml`](configs/config.yaml)); most scripts in `scripts/` also
load it explicitly (`paths=cluster`). Files reached through `paths.repo`, such as
`configs/dataset/codenet_selected.yaml`, are read and written in the checkout named there, not
in the checkout the command runs from. This is why the first step of this guide is to set
`repo` and `wmb` in that file of your clone.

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

Use a separate clone (`git clone`) for each checkout, not `git worktree`. In a linked worktree,
`git submodule sync` and `git submodule update --init` write the submodule URLs into the git
configuration shared with the main checkout, so a branch with a different `.gitmodules` changes
the URLs of the other checkout too.

The attack tools that are not Python packages (Node.js and Java tools, ADR-012) are installed with:

```bash
bash scripts/run/00_setup/run.sh tools --run
```

## 7. Phases

### 7.0 How the phase scripts work

Every phase is one script, `scripts/run/<NN>_<name>/run.sh STEP [ARGS]`, run from `$REPO` on the
login node. [`scripts/run/README.md`](scripts/run/README.md) describes them in detail; in short:

- **Show first.** Without `--run` a script only prints the plan: the exact command, the SLURM
  jobs and the cells of each job (`bench submit --dry-run`). Nothing is submitted or written.
- **The original commands.** Phases 10–70 call, unchanged, the `scripts/submit_*.sh` scripts that
  produced the original results (they hold the languages of each method, the splits and the
  sources). The table in `scripts/run/README.md` maps each step to its historical script.
- **Queue.** At most 10 jobs per user. With `--run` the script stops, without calling anything,
  when no slot is free, and stops when the plan has more jobs than free slots. `JOBS` (default: the
  free slots) is the number of parallel jobs per resource profile: a submission with CPU and GPU
  cells can create up to `2 × JOBS` jobs, which the plan shows.
- **Nothing is recomputed or overwritten.** A cell whose outputs are all complete is skipped
  by the job. `force=true`, `--allow-concurrent` and the `FORCE` variable are refused, and
  `bench submit` refuses jobs that could run the same cells as jobs already queued.
- **Logs.** With `--run` the output is copied to a new file
  `$WMB/logs/run/<phase>_<step>_<user>_<YYYYMMDD_HHMMSS>.log` (`<user>` is `$USER`). Job logs are in
  `$WMB/artifacts/_slurm/<stage>/<job id>/`.
- **K/M.** Steps with many cells take a share `K/M`: `1/1` runs all the cells; `1/2` and `2/2`
  split them between two people. The shares are disjoint and deterministic.
- **Checking a phase.** A job that left the queue has finished its cells only if the `status`
  step of its phase reports the step `COMPLETE`. Otherwise the same command is run again, and it
  resumes from the completed cells.

Indicative times below are the allocated time of the original jobs (`sacct`, jobs of one of the
two users from September 2026; earlier milestones and the jobs of the other user are not
included), or the estimates written in the logs. They depend on the queue and on the GPU type.

| Phase | Script | Milestones | Reported numbers (`docs/milestone_logs/`) |
|---|---|---|---|
| 00 | `00_setup` | M0, M1 | `M0_cluster.txt`, `M1_cluster.txt` (checks only) |
| 10 | `10_data` | M2, M9, M13 | `M2_cluster.txt`, `M9_l2_baseline.txt`, `M13_l3_baseline.txt` |
| 20 | `20_baseline` | M3, M4, M9, M13 | `M3_cluster.txt`, `M4_cluster.txt`, `M9_l2_baseline.txt`, `M13_l3_baseline.txt` |
| 30 | `30_dev_watermark` | M6, M7 | `M6_summary.md`, `M7_summary.md`, `M7_metrics.txt` |
| 40 | `40_hpo` | M8, M9 | `M8_summary.md`, `M8_hpo_<method>.txt`, `M9_hpo_final_<method>.txt` |
| 50 | `50_test` | M10, M13 | `M10_freeze_<method>.txt`, `M10_test_<method>.txt` |
| 60 | `60_attacks` | M10, M11 | `M10_attacks_<method>.txt`, `M11_attacks_<attack>_<method>.txt`, `M11_summary.md` |
| 70 | `70_imperceptibility` | M12 | `M12_<method>.txt`, `M12_acw_format.txt` |
| 80 | `80_reports` | M14 | report tables and figures |

The order is the order of the phases. Inside a phase, the order of the steps is given in its
`--help`. Methods go one at a time: `METHOD` is one of `sweet`, `acw`, `stone`, `promptmark`,
`mcgmark` (`python scripts/run/lib/matrix.py methods`).

### 7.1 Phase 00: setup and checks

Sections 3, 5 and 6. Once per checkout:

```bash
bash scripts/run/00_setup/run.sh all --run        # submodules, patches, contracts, tools, sandbox, doctor
SANDBOX=l3 bash scripts/run/00_setup/run.sh sandbox --run
bash scripts/run/00_setup/run.sh selftest --run   # 1 CPU job, a few minutes, no model and no data
```

`selftest` checks that jobs start, read the configuration and write an artifact with its
manifest. With `--test-root` it writes into a new folder `$WMB/_prove_pulizia/<timestamp>/`
and checks that the jobs run the code of this checkout.

### 7.2 Phase 10: data

```bash
bash scripts/run/10_data/run.sh l1 --run   # bench submit --jobs 1 stage=prepare_data levels=[L1]
                                           # (originally: bench stage=prepare_data levels=[L1] in a CPU job, M2)
bash scripts/run/10_data/run.sh l2 --run   # scripts/submit_l2.sh data
bash scripts/run/10_data/run.sh l3 --run   # scripts/submit_l3.sh data
bash scripts/run/10_data/run.sh status
```

- Produces the problems, splits and negatives of each level and language
  (`$WMB/artifacts/data/problems/<level>_<language>.parquet` and related files); L2 also writes the
  combined dev negatives of L1+L2.
- One CPU job per level, about 10 minutes (longest original job: 12 min; L1 took 199 s,
  `M2_cluster.txt`).

#### CodeNet selection (M9, before `l2`)

The 250 problems of L2 (ADR-011) are listed in
[`configs/dataset/codenet_selected.yaml`](configs/dataset/codenet_selected.yaml), with the number of
problems left after each criterion. `l2` reads this file. It was made with one CPU job on `defq`
(32 CPUs, 64 GB, limit 8.5 h):

```bash
sbatch scripts/m9_codenet_select.sh     # original command; do not use it (see the warning below)
```

To repeat the selection in a new clone, use the step `codenet_select` of phase 10. It submits
[`scripts/run/10_data/codenet_select.sbatch`](scripts/run/10_data/codenet_select.sbatch): the
same steps and commands in your clone, with the logs in a new folder
`$WMB/logs/run/10_data_codenet_select_<user>_<timestamp>/`. The committed selection must be moved
away first (the step never replaces an existing file), and compared afterwards:

```bash
mkdir -p "$WMB/logs/run"
mv configs/dataset/codenet_selected.yaml "$WMB/logs/run/codenet_selected.committed.yaml"
bash scripts/run/10_data/run.sh codenet_select          # checks and shows the job
bash scripts/run/10_data/run.sh codenet_select --run    # submits it
# when the job has ended:
diff "$WMB/logs/run/codenet_selected.committed.yaml" configs/dataset/codenet_selected.yaml
```

Before submitting, the step stops if `paths.repo` or `paths.wmb` are not your clone and `$WMB`,
if `configs/dataset/codenet_selected.yaml` exists, or if `$WMB/tmp/codenet` exists and was not
created by this step for the same clone. A job that reaches its time limit is resumed by running
the step again: steps 1 and 2 are skipped when their marker files exist, step 3 resumes where it
stopped. It also extracts with `--skip-old-files`, so it never replaces an extracted file.

The steps, in order:

1. `python scripts/codenet_select.py candidates`: criteria on metadata and text; writes
   `$WMB/tmp/codenet/candidates.json` and `extract_list.txt`;
2. extraction of the selected submissions from `$WMB/datasets/Project_CodeNet.tar.gz`
   (`tar -xzf ... -T extract_list.txt`), then the marker `$WMB/tmp/codenet/extracted.ok`;
3. `python scripts/codenet_select.py validate`: canonical solution and 5 negatives of each
   candidate in the sandbox (resumes where it stopped);
4. `python scripts/codenet_select.py finalize`: writes `codenet_selected.yaml`, or stops with
   exit code 1 if fewer than 250 problems are eligible;
5. `python scripts/codenet_preview.py` and `python scripts/compare_dev_negatives.py`: prompt
   preview and comparison of the dev negatives (read-only).

Time: two jobs; the longer one took 158 minutes.

> **Warning: `scripts/m9_codenet_select.sh` overwrites files of the original checkout.** It always runs in
> `/mnt/beegfs/did_tesi_nlp_330/icipriano/repo_wm_bench` (fixed in the script), wherever it is
> submitted from, and:
> - step 1 rewrites `docs/milestone_logs/M9_codenet_select.txt` (`tee`), and steps 2–4 append to it;
> - step 5 rewrites `docs/milestone_logs/M9_codenet_preview.txt` and `M9_negatives_compare.txt`
>   on every run;
> - step 4 rewrites `configs/dataset/codenet_selected.yaml` of the checkout named by `paths.repo`
>   (section 2), even when run from another checkout.
>
> Do not run it on the original cluster: the committed selection and logs would be replaced.

### 7.3 Phase 20: baseline generation and execution

```bash
bash scripts/run/20_baseline/run.sh l1 1/1 --run           # GPU
bash scripts/run/20_baseline/run.sh groundtruth --run      # 1 CPU job, about 1 min
bash scripts/run/20_baseline/run.sh execute_l1 1/1 --run   # after groundtruth and l1
bash scripts/run/20_baseline/run.sh l2_canonical --run
bash scripts/run/20_baseline/run.sh l2_baseline --run      # GPU
bash scripts/run/20_baseline/run.sh l2_execute --run       # after l2_baseline
bash scripts/run/20_baseline/run.sh l3_canonical --run     # needs sandbox_l3
bash scripts/run/20_baseline/run.sh l3_baseline --run      # GPU; MODELS=<model> to split between users
bash scripts/run/20_baseline/run.sh l3_execute --run       # after l3_baseline
bash scripts/run/20_baseline/run.sh status
```

- Produces the unwatermarked samples of both models (6 per prompt on L1) and their test
  results.
- Times: baseline generation jobs took up to 3.2 h each on GPU (15 jobs, 10 GPU-hours in all);
  execution jobs up to about 2 h each on CPU (0.5–4 s per problem, `M4_cluster.txt`).
- Reported numbers: extraction rates (`M3_cluster.txt`), Pass@1 of the canonical solutions
  (100%) and of the baseline with confidence intervals (`M4_cluster.txt:3491-3535`), and the L2
  and L3 baselines (`M9_l2_baseline.txt`, `M13_l3_baseline.txt`; `80_reports/run.sh l3`).
- The logs `M3_cluster.txt` and `M4_cluster.txt` were completed by `scripts/close_m3.sh` and
  `close_m4.sh` (section 8): do not run them again. Their reports are printed by
  `scripts/report_baseline.py` and `scripts/report_execution.py`.

### 7.4 Phase 30: watermarked generation and detection on L1 dev (default configuration)

For each method, with its default hyper-parameters:

```bash
bash scripts/run/30_dev_watermark/run.sh promptmark_freq --run         # once, before PromptMark
bash scripts/run/30_dev_watermark/run.sh watermark METHOD 1/1 --run
bash scripts/run/30_dev_watermark/run.sh twin mcgmark 1/1 --run        # MCGMark only (D20, D25)
bash scripts/run/30_dev_watermark/run.sh execute METHOD 1/1 --run      # after watermark
bash scripts/run/30_dev_watermark/run.sh detect METHOD 1/1 --run       # after watermark
bash scripts/run/30_dev_watermark/run.sh calibrate METHOD --run        # after detect
bash scripts/run/30_dev_watermark/run.sh metrics METHOD --run          # after execute and calibrate
bash scripts/run/30_dev_watermark/run.sh report METHOD
```

- Produces watermarked samples, their Pass@1, detection scores of positives and negatives,
  provisional thresholds on the human dev negatives and metrics with confidence intervals.
- Times: watermarked generation on GPU from minutes to about 5.5 h per job (ACW runs on CPU:
  about 1 h 10 min with 2 jobs, `M6_summary.md`); detection with ACW on CPU takes the longest
  (jobs up to 7 h).
- Reported numbers: `M7_summary.md:130-174` and `M7_metrics.txt` (`report` step).
- The oracle checks of M5–M6 (`scripts/oracle_stone.sh`, `scripts/oracle_method.sh`) verify the
  integration of each method against its original code; they are not needed to reproduce the
  numbers.

### 7.5 Phase 40: hyper-parameter search (L1 dev, then L2 dev and final choice)

For each method, first on L1, then on L2:

```bash
bash scripts/run/40_hpo/run.sh l1 trajectories promptmark 1/1 --run   # PromptMark only (ADR-009)
bash scripts/run/40_hpo/run.sh l1 watermark METHOD 1/1 --run
bash scripts/run/40_hpo/run.sh l1 execute METHOD 1/1 --run
bash scripts/run/40_hpo/run.sh l1 detect METHOD 1/1 --run
bash scripts/run/40_hpo/run.sh l1 calibrate METHOD --run
bash scripts/run/40_hpo/run.sh l1 tune METHOD --run
bash scripts/run/40_hpo/run.sh status l1 METHOD
# the same with l2 (plus 'l2 twin mcgmark 1/1' first): final thresholds and choice on L1+L2
```

- Produces one set of samples, scores and thresholds per configuration of
  `configs/hpo/<method>.yaml`; `tune` writes the chosen configuration (provisional on L1, final on
  L1+L2 in `hpo/selected_L1L2`, with thresholds in `thresholds/.../L1L2/`). Configurations already
  done (e.g. the default of phase 30) are skipped.
- Times: estimated cost of the grids of M8+M9 (`docs/hpo_grids.md`): SWEET about 116 GPU-hours,
  STONE 17, PromptMark 50, ACW 33 CPU-hours; costs per sample in `M8_cost.txt`.
- Reported numbers: `M8_summary.md:308-329`, `M8_hpo_<method>.txt` and
  `M9_hpo_final_<method>.txt` (`80_reports/run.sh hpo --method METHOD [--final]`).
- SWEET was extended with a larger grid (D31). That extension ran in the closing chains (section 7.6).

#### PromptMark replay check on L2 (M9)

A check, not a result. The grid of PromptMark is rebuilt from one trajectory per green-list size
(ADR-009); two configurations are also run for real on a few L2 dev problems, and must match
the rebuilt ones character by character, with the correctness loop off (D27). Run it after
`l2 trajectories promptmark`: one GPU job on `gpuq` (limit 2 h; the original job took 33 min).
The original log is `M9_promptmark_replay_l2.txt` (the L1 check is `M8_promptmark_replay.txt`).

```bash
bash scripts/run/40_hpo/run.sh replay_l2 [--run]
```

The step submits [`scripts/run/40_hpo/replay_l2.sbatch`](scripts/run/40_hpo/replay_l2.sbatch),
which runs `python scripts/verify_promptmark_replay.py --level L2` in your clone. The output goes
to `M9_promptmark_replay_l2.txt` and the files of the method worker to `work/`, both in a new
folder `$WMB/logs/run/40_hpo_replay_l2_<user>_<timestamp>/`. The line `RESULT:` gives `OK` or the
number of mismatches. The step stops before submitting if `paths.repo` or `paths.wmb` are not
your clone and `$WMB`.

The original command was `OUT=<new name> sbatch scripts/m9_promptmark_replay_l2.sh`. Do not use
it: it always runs in `/mnt/beegfs/did_tesi_nlp_330/icipriano/repo_wm_bench` (fixed in the
script), writes its output to `docs/milestone_logs/$OUT` of that checkout (default
`M9_promptmark_replay_l2_2.txt`; it stops if the file exists), and writes the worker files to
`$WMB/tmp/promptmark_replay_L2`, the folder of the original run.

### 7.6 Phase 50: freeze and L1 test

```bash
bash scripts/run/50_test/run.sh freeze METHOD --run            # login node, seconds
bash scripts/run/50_test/run.sh twin mcgmark 1/1 --run         # MCGMark only
bash scripts/run/50_test/run.sh watermark METHOD 1/1 --run
bash scripts/run/50_test/run.sh execute METHOD 1/1 --run       # after watermark
bash scripts/run/50_test/run.sh detect METHOD 1/1 --run        # after watermark
bash scripts/run/50_test/run.sh metrics METHOD --run           # after execute and detect
bash scripts/run/50_test/run.sh status METHOD
```

- `freeze` writes `$WMB/artifacts/freeze/<method>.json` (ADR-013): the final configuration and
  the sha256 of the selection and thresholds of each cell. A method already frozen is not frozen
  again: the command prints the existing record. Without a freeze record the test phase refuses
  to plan.
- Times: watermarked generation of the test split up to about 4 h per GPU job (MCGMark).
- Reported numbers: `M10_freeze_<method>.txt`, `M10_test_<method>.txt`
  (`80_reports/run.sh metrics --method METHOD --split test --final`).

#### Closing chains (M13, M14, SWEET)

The last part of the benchmark ran as chains of dependent submissions, defined in
[`src/bench/chains.py`](src/bench/chains.py) (`all_steps`) and planned in
`docs/milestone_logs/M13_M14_plan.md`. Each step is one `bench submit` (stage and overrides) with
an owner, `ivan` or `simone`; a step is done when all the outputs of its cells exist, and starts
when the steps it needs are done (or with `afterok` on their jobs). Order of the steps:

1. SWEET: the D31 extension of its grid on L1 and L2 dev (watermark, execute, detect), the
   thresholds on L1+L2 and the choice of the configuration again (`tune` with `force=true`),
   the freeze, L1 test, attacks T1–T4 with the negative control, M12, then L2 test and L3;
2. baselines of L2 test and L3;
3. PromptMark, STONE, MCGMark and ACW on L2 test and L3 (ACW only with `--with-acw`: it needs a
   valid Sourcery licence);
4. the attack T2.4k (truncation in k, ADR-014 section 2.3) of every method on L2 test (CodeNet)
   and L3 (ClassEval).

Commands (login node; `loop` runs for days, so start it inside `tmux`):

```bash
python scripts/chains.py status                          # state of every step; read-only
python scripts/chains.py run --owner ivan --dry-run      # what one round would submit
python scripts/chains.py loop --owner ivan [--with-acw]  # one round every 30 minutes until done
python scripts/chains.py reset --owner ivan --only acw/L3/ --reason "..."   # after 3 failures
```

`bash scripts/run/50_test/run.sh chains_status` runs the first command. Each owner runs only
their own steps, with their own 10 queue slots.

Time (estimate before the run, `M13_closing_cost_4.txt`, without queue waits): `simone`
439 GPU-hours and 30 CPU-hours, critical path 68 h (SWEET); `ivan` 45 GPU-hours without ACW,
170 with ACW on L2 test and L3.

> **Warning: what the chains rewrite or cancel.**
> - `run` and `loop` rewrite their state files `$WMB/logs/chains/state_<owner>__<user>.json` and
>   append to `$WMB/logs/chains/loop_<owner>.log`; a lock file `lock_<owner>` exists during a round.
> - The step `sweet/d31/tune` runs `tune` with `force=true`. It counts as done only when the state
>   files record a successful submission, so with the state files missing it recomputes the
>   choice of SWEET on L1+L2 and overwrites it.
> - Jobs of a step that wait on a failed step (`DependencyNeverSatisfied`) are cancelled with
>   `scancel` and the step is retried, up to 3 attempts.
> - `chains.py` uses `paths=cluster` (section 2).
>
> `scripts/run/` does not start the chains. `--smoke` runs every chain on a small copy in
> `$WMB/smoke/` (prepared by `scripts/smoke_seed.py`, see `scripts/smoke_test.sh`).

### 7.7 Phase 60: attacks

After phase 50, for a frozen method:

```bash
bash scripts/run/60_attacks/run.sh pools --run                         # once, before T1.3/T1.4
bash scripts/run/60_attacks/run.sh attack METHOD T1.4 1/1 --run
bash scripts/run/60_attacks/run.sh execute METHOD T1.4 1/1 --run       # after attack
bash scripts/run/60_attacks/run.sh detect METHOD T1.4 1/1 --run        # after attack
bash scripts/run/60_attacks/run.sh metrics METHOD T1.4 --run           # after execute and detect
bash scripts/run/60_attacks/run.sh status METHOD T1.4
```

- Attacks and their grids are in `configs/attack/*.yaml` (ADR-012, ADR-014): T1.1–T1.5, T2.1,
  T2.2 (attacker LLM on GPU; pilot `scripts/pilot_t2_2_cpp.sh` first), T2.4, T3.1 (second key;
  steps `k2_*`), T4.1. T2.3 is disabled. Several attacks can be given at once (`T1.1,T1.2`).
  The negative control of T2.2 (D34) uses the steps `control_attack all`, `control_detect` and
  `control_metrics`.
- `AFTER=attack` (or `AFTER=execute,detect`) makes the jobs wait for the jobs of an earlier step.
- Times: attack jobs up to about 4 h (GPU attacks); detection of attacked ACW samples on CPU
  up to 7 h per job. T3.1 estimates in `M11_t3_1_cost.txt`.
- Reported numbers: `M10_attacks_<method>.txt`, `M11_attacks_<attack>_<method>.txt`,
  `M11_t2_2_control_*.txt` (`80_reports/run.sh attacks|control METHOD ATTACKS`).
- The attack tools must be installed first (phase 00 `tools`). ACW needs a valid Sourcery token
  in its environment.

### 7.8 Phase 70: imperceptibility and capacity

```bash
bash scripts/run/70_imperceptibility/run.sh perplexity METHOD 1/1 --run   # GPU
bash scripts/run/70_imperceptibility/run.sh logreg METHOD 1/1 --run       # CPU
bash scripts/run/70_imperceptibility/run.sh unixcoder METHOD 1/1 --run    # GPU
bash scripts/run/70_imperceptibility/run.sh metrics METHOD --run          # after the three above
bash scripts/run/70_imperceptibility/run.sh status METHOD
```

- ACW also has `logreg_fmtfree`, `unixcoder_fmtfree` and `acw_format` (ADR-015 section 7).
- Times: perplexity a few minutes per job; UniXcoder up to about 1.5 h per job; logreg and metrics
  minutes.
- Reported numbers: `M12_<method>.txt`, `M12_acw_format.txt` (`80_reports/run.sh m12 METHOD`).

### 7.9 Phase 80: reports

Read-only steps print the tables of the logs again from the artifacts:

```bash
bash scripts/run/80_reports/run.sh metrics --method METHOD --split test --final
bash scripts/run/80_reports/run.sh hpo --method METHOD --final
bash scripts/run/80_reports/run.sh attacks METHOD T1.4
bash scripts/run/80_reports/run.sh m12 METHOD
bash scripts/run/80_reports/run.sh l3
bash scripts/run/80_reports/run.sh final "$WMB/report_<date>" --run   # tables and figures (M14)
```

`final` runs `scripts/report.py --out DIR` into a folder that must not exist yet. It builds the
CSV and LaTeX tables, the figures and a README with the exclusions and deviations of
[`configs/report/annotations.yaml`](configs/report/annotations.yaml). It never writes into the
artifacts or into the repository.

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
- **Artifacts shared with other branches.** `$WMB/artifacts` is also used by later work on other
  branches, which may rewrite the metrics artifacts with more metrics. The report then prints
  the extra rows too. Checked on 16 December 2026: the test tables printed again for STONE,
  PromptMark and ACW are identical to their `M10_test_<method>.txt` logs. For MCGMark, every row
  of `M10_test_mcgmark_outliers.txt` is printed with the same values, plus one row
  `message_accuracy_detected` in each of the two configurations `6c30ca18a68e` and
  `697c5eb78b23`. That metric is not computed by the code of this branch.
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
5. **Phases.** The scripts in `scripts/run/` read the list of methods from the configuration
   (`scripts/run/lib/matrix.py`). The historical `scripts/submit_*.sh` scripts they call list
   the languages of the five original methods and refuse other methods: for a new method, add
   new phase folders (step 6) with their own `bench submit` commands, using `run_bench_submit` of
   `scripts/run/lib/common.sh`, instead of editing the historical scripts.
6. **New phases.** A new phase is a new folder `scripts/run/<NN>_<name>/run.sh`, with a number
   that is not taken (phases are numbered in tens, so there is room between existing phases). It
   reuses `scripts/run/lib/common.sh` for the checks and for `bench submit`, and gets its own
   section here and in `scripts/run/README.md`.

**Phase numbers.** The phases of this benchmark use `00` to `80`. The numbers from `100` to `190`
(`100`, `110`, ..., `190`) are reserved for MultiMark, the method of the thesis, which will be
added from another branch; other new phases take a free number outside that range.

## 10. Additional components

Parts of the project that are developed on other branches (MultiMark, and further work on the
benchmark) are documented each in its own file `docs/reproducing/<part>.md`, with the same
structure as this guide: requirements, environments, data, and one section per phase with its
command, outputs, times and reported numbers. Their phases use the numbers reserved in section 9.
When a part is added, the rest of this guide stays as it is: only a row is added to the table below.

| Part | Document | Phases |
|---|---|---|
| (none yet) | | |
