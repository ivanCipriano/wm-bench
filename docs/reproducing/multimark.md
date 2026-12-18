# Reproducing the MultiMark results (post-hoc methods, P0–P8)

This guide covers the part of wm-bench that adds the two post-hoc watermarking methods of the
thesis, `mcss` and `multimark`, the P8 methods `multimark_m4` … `multimark_m24`, and the
analyses built on them (P7.a, P7.b, P7.c). It follows the structure of
[`REPRODUCING.md`](../../REPRODUCING.md) and uses the same conventions: `$REPO` is the root of a
checkout, `$WMB` the data folder outside the repository, and every command is run from `$REPO`.
Read sections 1–7.0 of `REPRODUCING.md` first: environments, data, models, images and the way the
phase scripts work are the same.

The phase scripts are in [`scripts/run/`](../../scripts/run/), folders `100`–`180`. Like the other
phases, each script **only shows** what it would do unless it is given `--run`.

## Contents

1. [Overview](#1-overview)
2. [Requirements](#2-requirements)
3. [Development history, P0–P4 (phase 110)](#3-development-history-p0p4-phase-110)
4. [Freeze of `mcss` and `multimark` (phase 120)](#4-freeze-of-mcss-and-multimark-phase-120)
5. [Clean test on L1, L2 and L3 (phase 130)](#5-clean-test-on-l1-l2-and-l3-phase-130)
6. [Attacks, T3.1, imperceptibility and capacity (phase 140)](#6-attacks-t31-imperceptibility-and-capacity-phase-140)
7. [P7.a: T1.6 and T2.5 for ACW, STONE and MCGMark (phase 150)](#7-p7a-t16-and-t25-for-acw-stone-and-mcgmark-phase-150)
8. [P7.b human code and P7.c flip rate (phase 160)](#8-p7b-human-code-and-p7c-flip-rate-phase-160)
9. [P8: message length (phase 170)](#9-p8-message-length-phase-170)
10. [Reports and reported numbers (phase 180)](#10-reports-and-reported-numbers-phase-180)
11. [Deviations and limits](#11-deviations-and-limits)
12. [Times and queue slots](#12-times-and-queue-slots)

## 1. Overview

| Method | What it is | Frozen configurations |
|---|---|---|
| `mcss` | MCSS baseline, implemented in the MultiMark library | main `1d3087c73439` |
| `multimark` | MultiMark, multi-bit post-hoc watermark (24-bit message) | prudent `e52b040770df`, high_capacity `3fed1f1c1e24` |
| `multimark_m4` … `multimark_m24` | MultiMark with messages of 4–24 bits (P8, ADR-020) | 22 configurations, `freeze/multimark_m*.json` |

The post-hoc methods mark code that was already generated: they read the baseline samples of
the five generation-time methods (phase 20 of `REPRODUCING.md`) and never use a GPU for marking.
The decisions are in ADR-019 (freeze and test of the post-hoc methods), ADR-018 (P7) and ADR-020
(P8), in [`docs/decisions/`](../decisions/). The specification of the library is
`third_party/multimark/PIPELINE_metodo.md`.

| Step | Phase | Status in this guide |
|---|---|---|
| Patched copies and checks | 100 | commands of the repository |
| P0–P4 development (dev split) | 110 | historical scripts and logs, read only |
| P6 freeze | 120 | commands of the repository (`scripts/run_p6.sh`, steps split) |
| P6 test: clean, attacks, T3.1, imperceptibility | 130, 140 | steps of the chains (`src/bench/chains.py`) |
| P7.a | 150 | steps of the chains (`p7a_steps`) |
| P7.b, P7.c | 160 | commands rebuilt from the headers of the logs |
| P8 | 170 | steps rebuilt from the P8 logs (section 9) |
| Reports | 180 | report scripts, into a new folder |

## 2. Requirements

- **Environment `posthoc`** (Python 3.11), used by the workers of `mcss` and `multimark`. It is
  built from [`environment-posthoc.yml`](../../environment-posthoc.yml); the exported package list is
  [`requirements-posthoc.lock`](../../requirements-posthoc.lock). After creating it, install
  `bench-contracts` with `bash scripts/install_contracts.sh posthoc`. Its interpreter is listed in
  [`configs/envs/envs.yaml`](../../configs/envs/envs.yaml).
- **MultiMark library** in `third_party/multimark`, pinned at
  `b2b6c18ea5303ab134f84f11d8b1de1c2bb5ec5a`. The library is not installed into the environment:
  the workers import the patched copies in `build/patched/`.
- **Patched copies.** `build/patched/multimark` (P6; fingerprint
  `f204ef4b29b88f30a3a46967d9317469bd2eaecca7bdb37816546eb90d63de9b`) and
  `build/patched/multimark_p8` (P8; b2b6c18 plus the 15 patches of `patches/multimark_p8/`, checked
  against `patches/multimark_p8/tree_3ffc8ff.txt`). The `config_hash` of every configuration
  depends on the `source_commit` of the copy, so a wrong copy changes every cell.
- **Results of the other phases.** Baseline samples and executions (phase 20), the L3 sandbox
  image (`$WMB/containers/sandbox_l3.sif` and `sandbox_l3_dir`), and for P7.a the frozen
  configurations and L1/L2 test of ACW, STONE and MCGMark (phases 50 and 60).

Phase 100 makes and checks the copies:

```bash
bash scripts/run/100_posthoc_setup/run.sh check                       # read only
bash scripts/run/100_posthoc_setup/run.sh patches multimark --run     # only if the copy is missing
bash scripts/run/100_posthoc_setup/run.sh patches multimark_p8 --run  # only if the copy is missing
```

`check` prints the gitlink and the HEAD of the submodule, the `source_commit` and the fingerprint
of the P6 copy, the tree of the P8 copy, and the `config_hash` of the frozen configurations, which
must be `1d3087c73439`, `e52b040770df` and `3fed1f1c1e24`.

**How the phases 100–180 run without `--run`.** These phases do not use `--test-root`: on an
empty store the test split of a frozen method is refused ("not frozen"). Instead, without `--run`,
the code of the checkout (`PYTHONPATH`, `paths.repo=<checkout>`) reads the real store under
`$WMB/artifacts`, and `WMB_WRITE_ROOT` points to a folder under `$WMB/_prove_refactor_ivan/` that
is never created, so the store refuses every write. `bench submit --dry-run` lists every planned
cell, complete or not; whether the cells are complete is checked with
`scripts/check_stage_done.py`. With `--run`, a step whose cells are all complete stops with
"nothing to do" before any `sbatch` and any write.

## 3. Development history, P0–P4 (phase 110)

The development rounds ran on the dev split and chose the configurations frozen in P6; no number
of the thesis comes from them. They are **not run again** from `scripts/run/`:

- the historical scripts write into `docs/milestone_logs/` and have no `--dry-run`;
- several report scripts check the patched copy at the commit of their round
  (`--expect-commit`), while the submodule is now at `b2b6c18`.

Phase 110 lists, read only, each round with its historical script and its logs, with their first
line (date, commit) and sha256:

```bash
bash scripts/run/110_posthoc_dev/run.sh logs            # all rounds
bash scripts/run/110_posthoc_dev/run.sh logs round4     # one round
```

| Round | Historical script | Logs in `docs/milestone_logs/` |
|---|---|---|
| P0–P1: sites, candidates, MCSS self-test | `scripts/inventory_sites.sh`, `scripts/codenet_extra.sh`, `scripts/mcss_band_detail.py`, `scripts/single_letter_choice.py` | `P0_*`, `P1_*` |
| P2 round 2 | `scripts/run_p2_round2.sh` | `P2_r2_*` |
| P2 round 3 (capacity) | `scripts/run_p2_round3.sh` | `P2_round3.txt` |
| P2 attacks on dev | `scripts/run_p2_attacks_dev.sh`, `scripts/check_rename_t1_4.py` | `P2_attacks_dev.txt`, `P2_rename_check_t1_4.txt` |
| P2 imperceptibility | `scripts/run_p2_imperceptibility_dev.sh`, `scripts/diag_imperceptibility_dev.py` | `P2_imperceptibility_dev.txt`, `P2_imperceptibility_diag_dev.txt` |
| P2 snake_case | `scripts/run_p2_snake_dev.sh` | `P2_snake_dev.txt` |
| P2 MCSS fix | `scripts/run_p2_mcssfix.sh` | `P2_*_mcssfix.txt`, `P2_rename_check_dev.txt` |
| P2 round 4 | `scripts/run_p2_round4.sh`, `scripts/inventory_sites.sh` | `P2_*round4*.txt`, `P2_inventory_r4.txt` |
| P3 neural proposer | `scripts/run_p2_p3.sh` | `P3_*` |
| P4 ablations, T2.5, 8/16 bits | `scripts/run_p4_dev.sh` | `P4_*` |
| Common checks | `scripts/check_metrics_compat.py`, `scripts/mcss_paper_attacks.py` | `P2_metrics_compat*.txt`, `P2_mcss_paper_attacks_none.txt` |
| Other | the command is in the first lines of the log | `P2_dev.txt`, `P2_t1_6_canonical.txt` |

## 4. Freeze of `mcss` and `multimark` (phase 120)

P6 freezes one configuration of `mcss` and two of `multimark` with their L1+L2 dev thresholds
(ADR-019, `configs/freeze/posthoc.yaml`). The original runs used `scripts/run_p6.sh`; phase 120
splits it into steps.

```bash
S=scripts/run/120_posthoc_freeze/run.sh
bash $S status mcss                          # read only: is the method frozen?
bash $S k2_detect multimark [--run]          # detection with the second key on L1+L2 dev
bash $S k2_calibrate multimark [--run]
bash $S aggregated_verify /new/dir [--run]   # CPU job: aggregated detection on dev
bash $S aggregated_calibrate /new/dir [--run]
FREEZE_APPROVED=yes bash $S freeze multimark --run   # login node; refused if already frozen
bash $S freeze_k2 multimark [--run]
```

A freeze is never redone: a method with its record in `freeze/` stops with "nothing to do", and a
new freeze would be a deviation (ADR-013). Outputs: `freeze/mcss.json`, `freeze/multimark.json`,
the k2 records and the aggregated thresholds. Logs: `P6_freeze_*`, `P6_aggregated_*`.

## 5. Clean test on L1, L2 and L3 (phase 130)

The test split ran through the chains (`python scripts/chains.py loop --owner ivan`), with the
steps of `bench.chains.posthoc_steps`. Phase 130 submits the same `bench submit` commands one at a
time, read from `src/bench/chains.py` by
[`chain_steps.py`](../../scripts/run/130_posthoc_test/chain_steps.py), without the loop and its
state files. On L3 the post-hoc methods mark only the ClassEval problems
(`posthoc_datasets=[classeval]`).

```bash
S=scripts/run/130_posthoc_test/run.sh
bash $S list mcss                     # steps L1-L3 watermark, execute, detect, metrics
bash $S verify mcss                   # planned cells with config_hash, and completeness
bash $S status mcss L1/watermark
bash $S submit mcss L1/watermark --run
bash $S check L1                      # scripts/check_test.py --level L1
```

Run a step only when the steps in its `after:` column are complete. Logs: `P6_check_test_*`,
`P6_metrics_test_*`.

## 6. Attacks, T3.1, imperceptibility and capacity (phase 140)

Same commands as phase 130 for the other steps of `posthoc_steps`: the attacks of each level
(`POSTHOC_ATTACKS`, with the chosen points of `POSTHOC_POINTS`), T3.1, the negative control of
T2.2 and the imperceptibility stages (`M12/...`).

```bash
S=scripts/run/140_posthoc_attacks/run.sh
bash $S list multimark
bash $S submit multimark L2/T1.4/attack --run
bash $S attacks multimark T1.4,T2.5 L1      # scripts/check_attacks.py
bash $S m12 multimark                       # scripts/check_m12.py
```

Logs: `P6_attacks_test_*`, `P6_t3_1_*` (version v3 is the valid one), `P6_capacity_*` (v3).

## 7. P7.a: T1.6 and T2.5 for ACW, STONE and MCGMark (phase 150)

P7.a adds the attacks T1.6 and T2.5 (developed in P2–P4) to the L1 and L2 test of the three
Python methods of owner `ivan`, with their frozen configurations and thresholds (ADR-018 §5). The
steps are `bench.chains.p7a_steps`; ACW also has the reduced points (`-reduced`).

```bash
S=scripts/run/150_p7a/run.sh
bash $S list acw
bash $S submit acw L1/T1.6-reduced/attack --run
bash $S attacks acw L1                      # scripts/check_attacks.py ... T1.6,T2.5
bash $S cost acw                            # scripts/estimate_closing_cost.py --only ...
```

Logs: `P7a_*`.

## 8. P7.b human code and P7.c flip rate (phase 160)

**P7.b** marks the human code of the test split with the three frozen configurations and measures
Pass@1 and detection (ADR-018 §6). **P7.c** measures, read only on the P6 detections, the flip
rate per channel and T2.1 by applied type. Each job writes only into a new folder `OUT`
(`WMB_WRITE_ROOT=OUT` in the job); the store is only read.

```bash
S=scripts/run/160_p7_analyses/run.sh
bash $S human_code_status L1 /existing/area      # read only (--dry-run)
bash $S human_code L1 /new/dir --run             # CPU job, Apptainer
bash $S human_code L1 /new/dir 20 --run          # trial on 20 items
bash $S flip_check_sites                         # read only
bash $S flip_rate /new/dir --run
bash $S by_type /new/dir --run
```

The original outputs are `$WMB/p7b_human_code/` (L3: `_v2/L3`), `$WMB/p7c_flip_rate_v2/` and
`$WMB/p7c_t2_1_by_type_v2/`. Logs: `P7b_human_code_L1.txt`, `_L2.txt`, `_L3_v2.txt`,
`P7c_flip_rate_v2.txt`, `P7c_t2_1_by_type_v2.txt`. The commands of P7.c are rebuilt from the
options of `scripts/p7c_flip_rate.py` and the headers of the logs (output folder); the resources of
P7.b come from `scripts/cluster/human_code_experiment.sh` (section 11).

## 9. P8: message length (phase 170)

P8 measures detection, capacity and sufficient sites of MultiMark for m ∈ {4, 8, 12, 16, 20, 24}
bits (ADR-020). Each length is a method, `multimark_m<m>`, with its grid
`configs/hpo/multimark_m<m>.yaml`; the campaign uses 22 configurations (four per length, two at
24 bits).

**Reconstructed commands.** The driver of P8 (`scripts/run_p8.sh`) was run from the login node
and is not in the repository. Its `bench submit` commands are rebuilt in
[`scripts/run/170_p8/p8_steps.py`](../../scripts/run/170_p8/p8_steps.py) from the logs
`docs/milestone_logs/P8_*.txt` and from ADR-020; each group of steps names its sources there
(`SOURCES`). The arguments are:

| Steps | Arguments | Source |
|---|---|---|
| all | `languages=[python] hpo.use_selected=false methods=[<m>] hpo.grid=<m>` | dry runs of `P8_phase0_v3.txt` §7 |
| `multimark_m24` | `hpo.points=['ebeb5a0753cd','21aaf172f06d']` (campaign) | `P8_phase0_v3.txt` §7, `P8_phase2a_submit_A.txt` |
| `check/*` (m24) | `levels=[L1] splits=[test] hpo.points=['e52b040770df','3fed1f1c1e24']`, 2 jobs | `P8_phase0_v3.txt` §7, `P8_phase1_submit.txt` |
| `dev/*` | `levels=[L1,L2] splits=[dev]`; watermark, detect, calibrate, 1 job each | `P8_phase0_v3.txt` §7, `P8_phase2a_submit_A.txt`, `_B.txt` |
| `L12/*`, `L3/*` | `splits=[test] attacks=[]`, `levels=[L1,L2]` or `[L3]`; 1 job per stage | **reconstructed**: phase 0 overrides with `splits=[test]`; job counts from `P8_phase3_<m>.txt` |
| `L3/*` | `posthoc_datasets=[classeval]` and the L3 image | **reconstructed** from "L3 ClassEval" and the image check in `P8_phase3_<m>.txt`, as in P6 |
| `*/metrics` | `detection.threshold_levels=[L1,L2]` | **reconstructed**: final L1+L2 thresholds (ADR-020 §6), as the chains of P6; the folder of the metrics depends on these levels, and the metrics of L3 are found complete in the store only with this override |
| `*/execute` | `execution.sources=[llm_watermarked]` (clean) or `[attacked]` | **reconstructed**: the logs count only the marked or attacked programs (16 cells, not the canonical and baseline ones), as the chains of P6 |
| `*/attacks/*` | `attacks=[...] attack_points=[...]`: 8 points on L1+L2, 3 on L3; attack 1 job, execute 2, detect 1, metrics 1 | **reconstructed** from ADR-020 §8 (points) with the hashes of `bench.chains`; job counts from `P8_phase4_<m>.txt` |

The reconstruction is checked against the store: `verify` plans every step with the code of the
checkout; every step must plan the number of cells of the logs, with the `config_hash` of the
campaign (`P8_phase2a_submit_A.txt`), and all of them must be complete in the store. The counts of the logs are 16 clean cells on
L1+L2 and 8 on L3 per length (8 and 4 for `multimark_m24`), 128 attacked cells on L1+L2 and 24 on
L3 (64 and 12).

```bash
S=scripts/run/170_p8/run.sh
bash $S list multimark_m4
bash $S verify multimark_m4                       # planned cells and completeness
bash $S check_m24                                 # 24-bit check (scripts/p8_check_m24.py)
bash $S submit multimark_m4 dev/watermark --run
FREEZE_APPROVED=yes bash $S freeze --run          # scripts/p8_freeze.py; stops if all frozen
bash $S submit multimark_m4 L12/attacks/attack --run
```

Order of the original run: 24-bit check (phase 1), dev and calibrate (phase 2a), freeze (phase
2b), clean test (phase 3), attacks (phase 4), report (phase 5, phase 180 here). Logs: `P8_phase*`,
`P8_report.txt`; outputs of the original run in `$WMB/p8_message_length/`.

## 10. Reports and reported numbers (phase 180)

Every report runs as a CPU job that reads the store and writes only into a new folder `DIR`:

```bash
S=scripts/run/180_posthoc_reports/run.sh
bash $S thesis /new/dir --run                        # scripts/report.py --with-p7a --with-capacity
bash $S posthoc /new/dir --run                       # scripts/report.py --with-posthoc
bash $S aggregated /new/dir --run                    # scripts/report_aggregated.py evaluate
bash $S capacity /new/dir multimark 3fed1f1c1e24 --run   # scripts/report_capacity.py
bash $S examples /new/dir --run                      # scripts/report_attack_examples.py
bash $S p8 /new/dir --run                            # scripts/report_p8.py
```

| Number | Where it is read (original run) | Produced by |
|---|---|---|
| TPR@1% FPR, AUROC, Pass@1, ΔPass@1 of `mcss` and `multimark`, L1–L3 test, clean and attacked | `metrics_long.csv` of the P6 report; `P6_report_test_v3.txt` | stage `metrics`; `scripts/report.py --with-posthoc` (`posthoc`) |
| The five methods with P7.a and the capacity of MCGMark | `$WMB/report_tesi_20261128_v2` | `scripts/report.py --with-p7a --with-capacity` (`thesis`) |
| TPR of the aggregated detection, FPR of the human negatives | `P6_aggregated_test.txt` | `scripts/report_aggregated.py` (`aggregated`) |
| `message_accuracy`, `bit_accuracy`, capacity by number of sites | `P6_capacity_test_<method>_<hash>_v3.txt` | `scripts/report_capacity.py` (`capacity`) |
| Code examples | `P6_examples_test.md` | `scripts/report_attack_examples.py` (`examples`) |
| ΔPass@1 on human code (P7.b) | `P7b_human_code_L1.txt`, `_L2.txt`, `_L3_v2.txt` | `scripts/human_code_experiment.py` (phase 160) |
| Flip rate per channel, T2.1 by type (P7.c) | `P7c_flip_rate_v2.txt`, `P7c_t2_1_by_type_v2.txt` | `scripts/p7c_flip_rate.py` (phase 160) |
| P8: TPR, `message_accuracy`, sufficient sites per m | `P8_phase3_check.txt`, `P8_phase4_check.txt`, `P8_report.txt`, `$WMB/p8_message_length/report/` | `scripts/check_stage_done.py`, `scripts/report_p8.py` (`p8`) |
| Metrics of the five methods unchanged after ADR-017 | `P2_metrics_compat.txt` | `scripts/check_metrics_compat.py` |

Compare a new report with the historical log by hand (for example with `diff`); the scripts never
write into `docs/milestone_logs/`.

## 11. Deviations and limits

**Deviations.** The entries of [`docs/deviations.md`](../deviations.md) for this part are: "P6 dei
metodi post-hoc" (freeze, check on the test split, test part), "P7.a", "P7.b", "P7.c(1)" and
"P8"; and D41 (the ClassEval classes excluded from Pass@1 on L3).

**Limits of reproducibility.**

- **Reconstructed commands.** The steps of P8 (section 9), the commands of P7.c (options of
  `scripts/p7c_flip_rate.py`, output folders from the headers of `P7c_*_v2.txt`) and the arguments
  of the capacity report (header of `P6_capacity_test_*_v3.txt`) are rebuilt; the steps of phases
  130–150 are the original ones (`src/bench/chains.py`).
- **Paths of the check scripts.** `scripts/check_test.py`, `scripts/check_attacks.py` and
  `scripts/freeze_method.py` use `paths=cluster` and accept no overrides, so they read `paths.repo`
  from `configs/paths/cluster.yaml`: set it to your clone, as the first step of `REPRODUCING.md`
  says.
- **Development reports.** The reports of P2 round 4, P3 and P4 check older library commits and
  cannot be reprinted with the copy at `b2b6c18` (section 3).
- **Resources** of the CPU jobs of phases 120, 160 and 180 (CPUs, memory, time) are estimates,
  not values recorded by the original runs.
- **GPU steps.** Without `WMB_GPU` the GPU jobs go to `gpuq` (A100); `WMB_GPU=h100` sends them to
  `aiq`. The chains chose the partition with fewer pending jobs.
- **Freezes** are never redone: phases 120 and 170 stop when the record exists, and need
  `FREEZE_APPROVED=yes`.

## 12. Times and queue slots

At most 10 jobs per user in the queue (`docs/cluster_info.md`). The phase scripts check the free
slots before submitting.

| Phase | Jobs per step | Time (original runs) |
|---|---|---|
| 100 `check` | none (login node) | seconds |
| 110 `logs` | none | seconds |
| 120 freeze | none (login node); aggregated: 1 CPU job | freeze: seconds; aggregated: limit 2 h |
| 130, 140, 150 | the `jobs` column of `list` (1–4) | see the job logs in `$WMB/logs/` |
| 160 | 1 CPU job | P7.b: limit 9 h per level; P7.c: limit 3 h |
| 170 | 1 (execute of the attacks: 2; 24-bit check: 2) | dev: watermark 4–5 min, detect 8–12 min per job (`P8_phase2a_submit_B.txt`) |
| 180 | 1 CPU job | limit 1–4 h |
