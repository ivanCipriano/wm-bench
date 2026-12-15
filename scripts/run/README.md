# `scripts/run/`: one script per phase

These scripts run the phases of the benchmark on the cluster, in the order described in
[`REPRODUCING.md`](../../REPRODUCING.md), section 7. Each phase starts with one command:

```bash
cd $REPO                                   # the root of the checkout
bash scripts/run/<NN>_<name>/run.sh --help
bash scripts/run/<NN>_<name>/run.sh STEP [ARGS]          # shows the plan, submits nothing
bash scripts/run/<NN>_<name>/run.sh STEP [ARGS] --run    # submits
```

## Structure

```
scripts/run/
  README.md
  lib/common.sh               shared checks, queue control, logs, test mode, calls to bench submit
  lib/matrix.py               methods, models, levels and languages, read from the Hydra configuration
  00_setup/run.sh             submodules, patches, contracts, tools, sandbox images, doctor, selftest
  10_data/run.sh              prepare_data of L1, L2, L3; CodeNet selection of L2
  10_data/codenet_select.sbatch  job of the step codenet_select
  20_baseline/run.sh          baseline generation and execution of L1, L2, L3
  30_dev_watermark/run.sh     watermark, execute, detect, calibrate, metrics on L1 dev (default configuration)
  40_hpo/run.sh               hyper-parameter search on L1 dev, then L2 dev and final choice on L1+L2;
                              PromptMark replay check on L2
  40_hpo/replay_l2.sbatch     job of the step replay_l2
  50_test/run.sh              freeze of a method and L1 test
  60_attacks/run.sh           attack pools and attacks T1-T4 on L1 test
  70_imperceptibility/run.sh  perplexity, classifiers and imperceptibility metrics
  80_reports/run.sh           reports from the artifacts
```

Phases are numbered in tens, so that a new phase can be inserted between two existing ones
without renumbering.

## Safety checks

Every script:

1. **Checks the environment** and stops with a message if something is wrong: it must run from
   the repository root, with `$WMB` present, `sbatch` and `squeue` available, and the `bench-core`
   interpreter at Python 3.11. It prints the branch and the commit, and warns when the checkout
   has local changes (job manifests then record `repo_dirty`).
2. **Shows before doing.** Without `--run` it prints the exact command and the plan of
   `bench submit --dry-run` (jobs, cells, profiles); nothing is submitted and nothing is written.
3. **Respects the queue limit** of 10 jobs per user (queued and running, from any folder or
   branch):
   - with `--run` it stops, before calling anything, if no slot is free;
   - `JOBS` (default: the free slots) is passed to the historical script;
   - `bench submit` sends up to `JOBS` jobs *per resource profile*, so a submission with CPU and
     GPU cells can create up to `2 × JOBS` jobs, the second group waiting for the first
     (`src/bench/pipeline/submit.py`). The script counts the jobs of the plan and stops if they are
     more than the free slots.
4. **Never recomputes or overwrites results.**
   - A job skips each cell whose outputs are all complete (manifest with `status: complete`).
   - Outputs are written atomically.
   - `force=true`, `--allow-concurrent` and the `FORCE` variable are refused.
   - `bench submit` refuses a submission whose cells may already be in jobs in the queue.
5. **Writes new logs only.** With `--run` all output is copied to
   `$WMB/logs/run/<phase>_<step>_<user>_<YYYYMMDD_HHMMSS>.log`, created with `noclobber`: the script
   stops if the file exists. `<user>` is `$USER` (characters other than letters, digits, `.`, `_`
   and `-` become `_`), because several users may share the same `$WMB`. Nothing is written to
   `docs/milestone_logs/`.
6. **Leaves time limits and partitions to `bench`.** Partition, account, QoS and `--time` come
   from [`configs/slurm/partitions.yaml`](../../configs/slurm/partitions.yaml) and
   [`configs/cluster/`](../../configs/cluster/): at most 7 h on `defq` and 5.5 h on `gpuq`/`aiq`, below
   the limits of the cluster (9 h and 7 h). The two steps that submit their own job script
   (`10_data codenet_select`, `40_hpo replay_l2`) go through `run_sbatch` in `lib/common.sh`,
   which reads partition, account and QoS from the same file, refuses a time limit over the
   partition's or over 09:00:00, and checks that one queue slot is free.

## Historical scripts called by each step

Phases 10-70 call the `scripts/submit_*.sh` scripts that produced the original results, unchanged,
with the arguments shown below and `--dry-run` for the plan. The historical scripts keep the
languages of each method, the splits and the sources. `--dry-run` is added by `run.sh`.

| Command | Historical command |
|---|---|
| `10_data l1` | `bench submit --jobs 1 stage=prepare_data levels=[L1]` (no historical script) |
| `10_data l2` | `scripts/submit_l2.sh data` |
| `10_data l3` | `scripts/submit_l3.sh data` |
| `20_baseline l1 K/M` | `scripts/submit_baseline_l1.sh K/M` |
| `20_baseline groundtruth` | `scripts/submit_execute_l1.sh groundtruth` |
| `20_baseline execute_l1 K/M` | `scripts/submit_execute_l1.sh execute K/M` |
| `20_baseline l2_<step>` | `scripts/submit_l2.sh canonical\|baseline\|execute` |
| `20_baseline l3_<step>` | `scripts/submit_l3.sh canonical\|baseline\|execute` |
| `30_dev_watermark promptmark_freq` | `bench submit --jobs 1 stage=promptmark_freq` (`scripts/submit_promptmark_freq.sh` has no `--dry-run`) |
| `30_dev_watermark watermark M K/M` | `scripts/submit_watermark_l1.sh M K/M` |
| `30_dev_watermark twin M K/M` | `scripts/submit_baseline_twin_l1.sh M K/M` |
| `30_dev_watermark execute\|detect M K/M`, `calibrate\|metrics M` | `scripts/submit_m7_l1.sh STEP M [K/M]` |
| `40_hpo l1 STEP M [K/M]` | `scripts/submit_hpo_l1.sh STEP M [K/M]` |
| `40_hpo l2 STEP M [K/M]` | `scripts/submit_hpo_l2.sh STEP M [K/M]` |
| `50_test freeze M` | `python scripts/freeze_method.py M` (login node) |
| `50_test STEP M [K/M]` | `scripts/submit_test_l1.sh STEP M [K/M]` |
| `60_attacks pools` | `scripts/submit_attack_pools.sh` |
| `60_attacks STEP M ATTACKS [K/M]` | `scripts/submit_attacks_l1.sh STEP M ATTACKS [K/M]` |
| `70_imperceptibility STEP M [K/M]` | `scripts/submit_m12.sh STEP M [K/M]` |

Read-only steps (no job):

| Command | Script |
|---|---|
| `10_data status`, `20_baseline status` | `scripts/check_l2.py`, `scripts/check_l3.py` |
| `30_dev_watermark report M` | `scripts/report_metrics.py --method M` |
| `40_hpo status l1\|l2 M` | `scripts/check_hpo.py M --level L1\|L2` |
| `50_test status M` | `scripts/check_test.py M` |
| `50_test chains_status` | `scripts/chains.py status` |
| `60_attacks status M ATTACKS` | `scripts/check_attacks.py M ATTACKS` |
| `70_imperceptibility status M` | `scripts/check_m12.py M` |
| `80_reports metrics\|hpo [OPTIONS]` | `scripts/report_metrics.py`, `scripts/report_hpo.py` |
| `80_reports attacks\|control M ATTACKS`, `m12 M`, `l3` | `scripts/check_attacks.py ... --report [--control]`, `scripts/check_m12.py M --report`, `scripts/check_l3.py --report` |

`80_reports final DIR --run` runs `scripts/report.py --out DIR`, into a folder that must not
exist; it never uses `--repo-copy`.

Steps with their own job script (not historical scripts; they repeat the commands of the
historical script in the current checkout, with logs in a new folder of `$WMB/logs/run/`):

| Command | Job script | Original command |
|---|---|---|
| `10_data codenet_select` | `10_data/codenet_select.sbatch` | `sbatch scripts/m9_codenet_select.sh` |
| `40_hpo replay_l2` | `40_hpo/replay_l2.sbatch` | `sbatch scripts/m9_promptmark_replay_l2.sh` |

Both stop before submitting unless `paths.repo` and `paths.wmb` of
`configs/paths/cluster.yaml` are the current checkout and `$WMB`. `codenet_select` also stops if
`configs/dataset/codenet_selected.yaml` exists or if `$WMB/tmp/codenet` was not created by this
step for the same checkout (REPRODUCING.md, section 7.2).

Two of the historical scripts rewrite a file of job IDs at each submission:
`scripts/submit_attacks_l1.sh` and `scripts/submit_m12.sh` write
`$WMB/logs/submit_ids/<step>_<method>_<attacks>_$USER.txt` and
`$WMB/logs/submit_ids/m12_<step>_<method>_$USER.txt`, read by `AFTER=` to chain the steps. Before
submitting, `run.sh` copies the current content of that file into its own log.
The folder can be shared by several users of the same `$WMB`: each file name ends with the `$USER`
that submitted, and `run.sh` reads and copies only the file of the current `$USER`.

### Not called from these scripts

| Script | Reason |
|---|---|
| `scripts/submit_promptmark_freq.sh` | no `--dry-run`; its single command is run directly |
| `scripts/close_m3.sh`, `close_m4.sh`, `close_m5.sh` | they append to historical logs in `docs/milestone_logs/` |
| `scripts/m9_codenet_select.sh`, `scripts/m9_promptmark_replay_l2.sh` | `sbatch` scripts bound to the original checkout, which write into `docs/milestone_logs/`; replaced by the steps with their own job script above |
| `python scripts/chains.py run\|loop\|reset` | re-runs the SWEET choice with `force=true` when its state files do not record it as done; run by hand as described in REPRODUCING.md, section 7.6 |
| `FORCE=1` with `submit_hpo_l2.sh tune` or `submit_l3.sh data` | recomputes completed results |

## Test mode (`--test-root`)

`--test-root` runs the code of this checkout even when `bench-core` has an editable install of
another checkout. It exports `WMB_REPO` and `PYTHONPATH` to this checkout and sets
`WMB_WRITE_ROOT` to a new folder `$WMB/_prove_pulizia/<YYYYMMDD_HHMMSS>/`, outside which the
artifact store refuses to write. It stops if `bench` or `bench_contracts` are imported from
another folder.

- `00_setup selftest --test-root --run` submits one CPU job that writes only into the new folder
  (Hydra overrides `paths.repo`, `paths.artifacts`, `paths.tmp`).
- In phases 10-70 `--test-root` is accepted only without `--run`: it shows the plan made with the
  code of this checkout. The historical scripts accept no extra overrides, so a submission would
  write into the real artifacts.

## Adding a phase

Create `scripts/run/<NN>_<name>/run.sh` with a free number (`100` to `190` are reserved for
MultiMark, see REPRODUCING.md section 9), starting from an existing phase:
`source ../lib/common.sh`, `run_parse_common`, `run_phase_start`, then `run_historical` for a
historical script or `run_bench_submit` for a new `bench submit` command. Add its section to
`REPRODUCING.md` and its rows to the tables above.
