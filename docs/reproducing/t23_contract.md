# Reproducing T2.3: round-trip translation with the translation contract

This guide covers attack T2.3 (SPEC §12) as it is implemented on the `t23-contract` branch: what
the attack does, where the reported numbers come from, how to run it again from this repository
and how to check it without running it. The general procedure (environments, data, phases) is in
[`REPRODUCING.md`](../../REPRODUCING.md); this guide only adds what is specific to T2.3.

## Contents

1. [What T2.3 is](#1-what-t23-is)
2. [Where the reported numbers come from](#2-where-the-reported-numbers-come-from)
3. [Running T2.3 again from wm-bench](#3-running-t23-again-from-wm-bench)
4. [Checking without running](#4-checking-without-running)
5. [Glossary](#5-glossary)
6. [Known limits](#6-known-limits)

## 1. What T2.3 is

T2.3 translates each watermarked sample into an intermediate (pivot) language and back, with the
same attacker LLM and decoding as T2.2 (Llama 3.1 8B Instruct, greedy, batches of 8,
`max_new_tokens` 2048; deviation D33 in [`docs/deviations.md`](../deviations.md)). The pairs are
the ones of the SPEC:

| Language of the sample | Pivot | Round trip |
|---|---|---|
| Python | Java | Python → Java → Python |
| Java | Python | Java → Python → Java |
| C++ | Java | C++ → Java → C++ |
| JavaScript | Python | JavaScript → Python → JavaScript |

The grid ([`configs/attack/t2_3_roundtrip.yaml`](../../configs/attack/t2_3_roundtrip.yaml)) has
**one frozen point**, arm b3 of the prompt pilot: `contract: b2`, `repair: true`,
`prompts_sha256 05edf6798ba713bae7952b9bdc22e9a595a5d420057a101e1e031ace9a22280f`. Its
`attack_params_hash` is `7efae97ce01e` in all four languages. The same point also has the
negative control of deviation D34 (`negative_control: [{}]`).

### The translation contract

One translation call, `translate(code, from, to, descriptor)`, is shared by T2.3 and by the
one-way translation of the companion project (M6, see the glossary). It has four parts:

- **Interface descriptor** (`describe` in
  [`contract.py`](../../src/bench/attacks/t2/contract.py)): top-level functions, top-level classes
  with their methods, and whether the code is a complete program. It is computed with tree-sitter
  from the code alone, never from the dataset, the level or the watermarking method. On the way
  back the descriptor is the one of the **original**, so the way back knows what to rebuild.
- **Static acceptance checks** (`check`): syntax, truncation, entry function wrapped, renamed or
  missing, missing or extra classes, extra top-level statements. They never run the tests.
- **Repair turn** (arm B3, in [`translate.py`](../../src/bench/attacks/t2/translate.py)): when a
  check fails, at most one more turn per step, built only from the defects found. The repaired
  answer is kept only if it has strictly fewer defects and adds no fatal defect (no code block,
  truncation, syntax error).
- **Imports and signatures of the original kept on the way back** (`keep_of`, `check_kept`): the
  step through the pivot language erases the types, and the HumanEvalPack tests call the methods
  with precise types and rely on the imports of the generated code. The backward request lists
  the import lines and (Java, C++) the typed signatures of the original.

The prompt texts are in
[`configs/prompt/attacks/translate_b/`](../../configs/prompt/attacks/translate_b/) and are
locked by one SHA-256 over the files used (`bundle_sha256`).

The forward step uses only step 1 of rule D4 (extraction of the code block, SPEC §10.6); the
backward step uses the whole rule D4, exactly as the other attacks. A failed extraction gives
`TOOL_ERROR` with the original code and `detail["step"]` (invariants I1 and I5).

### The translation state

Every attacked sample also gets a **translation state** in its `detail`
([`translation_status.py`](../../src/bench/attacks/translation_status.py)): the first of
`extract_fail_forward`, `extract_fail_backward`, `truncated`, `syntax_error`, `entry_wrapped`,
`entry_renamed`, `entry_missing`, `class_missing`, `extra_class`, `stray_toplevel`,
`signature_changed`, `import_missing`, `interface_ok`. The state is a diagnostic only: it never
changes the returned code or the status of the attack. `pivot_syntax_error` is a separate flag.

### Files

| File | Role |
|---|---|
| `src/bench/attacks/t2/roundtrip.py` | the attack (`RoundTripAttack`): v1 path and contract path |
| `src/bench/attacks/t2/translate.py` | prompts, batches and repair turn of the contract |
| `src/bench/attacks/t2/contract.py` | descriptor and static checks (no LLM) |
| `src/bench/attacks/translation_status.py` | translation state of a sample |
| `configs/attack/t2_3_roundtrip.yaml` | the frozen grid point (checked by SHA-256 in the freeze records) |
| `configs/prompt/attacks/translate_b/` | the frozen texts |
| `scripts/submit_attacks_l1.sh` | historical submission script (phase 60) |
| `scripts/show_attack_diffs.py` | diffs and translation states of attacked samples (see section 6) |
| `tests/unit/test_t23_*.py`, `tests/unit/test_attacks_t2.py` | unit tests |
| `tests/equivalence/t23_contract/` | equivalence tests (expected values computed at the branch point) |

The path without `contract` (**v1**, prompts `system_translate.txt` and `translate.txt`) is still
in the code as the reference arm of the pilot, but it is not a point of the grid.

## 2. Where the reported numbers come from

The T2.3 numbers were **not** produced by a run of this repository. They were produced by the
companion project **wm-crosslang**, which:

1. applies a patch of the `t23-contract` branch to a fixed copy of the benchmark at commit
   `f8776ad` (`f8776ad72ea16dd8a6813842ed29bb85cd728130`), one copy per version of the branch;
2. runs the pilot steps with its own scripts (`scripts/tr_p1.py`, `scripts/tr_p2.py`), which load
   the T2.3 modules of the patched copy;
3. runs the final re-run on L1 test with `scripts/t23_submit.sh` → `scripts/t23_bench.py` →
   `bench submit` of the patched copy. These are the steps of `scripts/submit_attacks_l1.sh`, but
   with `paths.artifacts` and `paths.tmp` moved to a separate folder and `WMB_WRITE_ROOT` set to
   that folder, so nothing is written into the shared artifacts of `$WMB`. The inputs (frozen
   methods, watermarked samples, thresholds) are copied from `$WMB/artifacts` and only read.

The scripts named above are files of wm-crosslang, not of this repository. The SHA-256 of the
patches below were recomputed on the patch files; the copy hashes are the ones recorded in the
decision log of wm-crosslang (SHA-256 of the manifest of each copy).

| Commit of `t23-contract` | Patch SHA-256 | Step | What it gives |
|---|---|---|---|
| `7e7828f` | `4bfae70ce1d005a853f5bd165e11819a18276c41283f70c730a086a1122d0420` | P1, short run | checks that the pipeline works; numbers not used |
| `be154db` | `d651c2aed51c049e673267118673684ae430174810a7627deb693317797fba31` | P1, arms v1, b1, b2, then b3 | conditional retention of each arm |
| `42be719` | `4f05265de25fdcdb520a77e3ed006510cb453e71f212724001275def14def1ed` | P1, second version of the texts (b2, b3) | choice of arm b3 |
| `82eca69` | `c47d075d3b05ab74f727d10acd7f5d599666b5732878ee2d4154cd6f1e2cfa92` | P2 (watermarked L1 dev), P3 (CodeNet L2 dev), frozen texts | retention on watermarked code and on L2; causes of the lost samples |
| `13ce3f2` | `92c407de350399abd6473ce2bf6d297a706ec94536bdc5335c0d94dcc2dcf9fb` | T2.3 enabled; **re-run on L1 test**, all frozen methods, plus the negative control | TPR, AUROC and ΔPass@1 after T2.3; FPR and AUROC of the control |

The copy used for the re-run on L1 test is `f8776ad` + patch `13ce3f2` + `build/patched` rebuilt
from the submodules and the patches (manifest SHA-256
`785a120d551ea5db32c1f3d7a16e076234fcb20e4f475948450e0dc3c0007c23`). The patched copies of the
methods are identical to the ones of `$WMB` (they enter the `config_hash` of the frozen
configurations).

### Relation with this branch

- All the commits of the table are in the history of this branch.
- The T2.3 files of `13ce3f2` (the four modules, the grid, the texts, the four test files,
  `show_attack_diffs.py` and `submit_attacks_l1.sh`) are byte-for-byte identical to the ones of
  the commit where this branch was synchronized with the main line of development (`852a359`):
  `git diff 13ce3f2 852a359 -- <files>` is empty.
- The later commits of this branch only reorganize and document the code. Their behaviour is
  pinned by the equivalence tests of `tests/equivalence/t23_contract/`, whose expected values
  were computed at `852a359`, by a dry run of the T2.3 cells (same cells and `config_hash`) and
  by a recomputation of the translation states from the artifacts of the re-run (see section 6).

## 3. Running T2.3 again from wm-bench

T2.3 goes through phase 60, like the other attacks ([`REPRODUCING.md`](../../REPRODUCING.md),
section 7.7). Before: phase 50 complete for the method (frozen configuration and L1 test). All
attack jobs of T2.3 use a GPU (`gpuq`); execution, detection and metrics follow the usual
resources of the method. No time measurements of the T2.3 jobs are recorded; the attack is one
GPU cell per (model, language), like T2.2.

From the repository root, on the login node (without `--run` every command only shows the plan):

```bash
bash scripts/run/60_attacks/run.sh attack METHOD T2.3 1/1 --run
AFTER=attack bash scripts/run/60_attacks/run.sh execute METHOD T2.3 1/1 --run
AFTER=attack bash scripts/run/60_attacks/run.sh detect METHOD T2.3 1/1 --run
AFTER=execute,detect bash scripts/run/60_attacks/run.sh metrics METHOD T2.3 --run
bash scripts/run/60_attacks/run.sh status METHOD T2.3
```

Negative control (D34): the attack on the unwatermarked baseline, once for all methods, then
detection and metrics per method:

```bash
bash scripts/run/60_attacks/run.sh control_attack all T2.3 1/1 --run
bash scripts/run/60_attacks/run.sh control_detect METHOD T2.3 1/1 --run
bash scripts/run/60_attacks/run.sh control_metrics METHOD T2.3 --run
```

Results, read-only:

```bash
bash scripts/run/80_reports/run.sh attacks METHOD T2.3
bash scripts/run/80_reports/run.sh control METHOD T2.3
```

`METHOD` is one of `sweet`, `acw`, `stone`, `promptmark`, `mcgmark`; the historical script
chooses its languages. These commands write into `paths.artifacts` of `$WMB`, the folder
shared by the users of the benchmark; the re-run of section 2 wrote into a separate folder
instead.

The read-only steps (`status` of phase 60 and phase 80) import the `bench` package installed in
`bench-core`, that is the checkout of the editable install
([`REPRODUCING.md`](../../REPRODUCING.md), section 3.1). If that checkout has T2.3 disabled,
they stop with `ConfigError: attack T2.3 is disabled`. From another checkout (a branch under
test), add `--test-root` to `status`; phase 80 does not take `--test-root`, so call its script
with the code of the checkout:

```bash
bash scripts/run/60_attacks/run.sh status METHOD T2.3 --test-root
PYTHONPATH="$PWD/src:$PWD/packages/bench-contracts" WMB_REPO="$PWD" \
  python scripts/check_attacks.py METHOD T2.3 --report
```

## 4. Checking without running

Plan of the T2.3 cells of a method with the code of the checkout, without submitting anything
(test mode of [`scripts/run/README.md`](../../scripts/run/README.md)):

```bash
bash scripts/run/60_attacks/run.sh attack stone T2.3 1/1 --test-root
```

The attacked outputs of every cell are under `attacked/T2.3/7efae97ce01e/...`: a different
`attack_params_hash` means that the grid point or its texts changed.

Tests (no GPU, a few seconds; `$WMB/bench-core/bin/python` as interpreter):

```bash
PYTHONPATH="$PWD/src:$PWD/packages/bench-contracts" python -m pytest -q \
  tests/unit/test_attacks_t2.py tests/unit/test_t23_contract.py \
  tests/unit/test_t23_roundtrip.py tests/unit/test_t23_translate.py
PYTHONPATH="$PWD/src:$PWD/packages/bench-contracts" python -m pytest -q \
  tests/equivalence/t23_contract
```

The equivalence tests run the descriptor, the checks, the translation state and the whole attack
with a scripted fake LLM on small hand-written cases, and compare every result (values, types,
order, exceptions) with the values stored in `tests/equivalence/t23_contract/data/`.

## 5. Glossary

The decision log cited here is the one of wm-crosslang; its entry «TR» (opened on 2026-12-01)
is about the automatic translation of code.

| Term | Meaning |
|---|---|
| Translation contract | The option chosen in entry «TR»: one call `translate(code, from, to, descriptor)` for T2.3 and M6, with the interface descriptor, the static checks, names kept, and a diagnostic separate from rule D4 |
| Imports and signatures kept on the way back | An addition of the same entry (2026-12-01): the backward request also carries the import lines and (Java, C++) the typed signatures of the original; defects `signature_changed` and `import_missing` |
| M6 | Experiment of wm-crosslang that translates in one direction only (one-way translation); it uses the same contract and reuses the forward step |
| P0 | Checks on the data before the pilot, without translating (signatures of the problems, I/O cases of CodeNet, baseline counts), and the first static checks |
| P1 | Prompt pilot on the unwatermarked baseline of L1 dev: arms v1, B1, B2, B3 |
| P2 | Integrity checks with the frozen texts on the watermarked samples of L1 dev |
| P3 | Run on CodeNet L2 dev, with a stopping rule |
| v1 | The original T2.3 prompts of the benchmark; reference arm of P1, not a grid point |
| B1, B2, B3 (b1, b2, b3) | B1: the contract; B2: B1 plus one synthetic example per direction (`oneshot.txt`); B3: the better of B1 and B2 plus one repair turn. Frozen: b3 = `contract: b2`, `repair: true` |
| R1, R2, R3 | Thresholds of the pilot for T2.3: R1 extraction, truncation and form defects (required); R2 retention in Python of at least 70% (target); R3 no pair worse than v1 (required) |
| O1, O2 | Thresholds for the one-way translation: O1 extraction, syntax and entry function defined (required); O2 retention Py → JS and JS → Py (target) |
| Conditional retention | Among the samples that pass the tests before the translation, the share that passes them after |
| Rule D4 | The single rule that extracts the code from a chat answer, the same for every method (SPEC §10.6); step 1 is the extraction of the code block only |
| I1, I5 | Invariants of the benchmark: no sample is dropped (a defect becomes a status); tests are run before and after every attack |
| D33, D34 | Deviations in [`docs/deviations.md`](../deviations.md): choices of T2.2 and T2.3 not fixed by the SPEC; the negative control on the unwatermarked baseline |
| Syntax-only validity | Validity is checked with the syntax only (tree-sitter, plus `ast.parse` in Python), never by compiling, because the benchmark treats the compilation of isolated functions as informative only |
| Constraints of the languages / of the benchmark | In the decision log, `[L]` marks a constraint that comes from the programming languages (for example: Java has no free functions), `[B]` one that comes from the benchmark (rule D4, I1, the HumanEvalPack tests) |

## 6. Known limits

- **One missing cell.** In the extraction of the metrics used for the thesis tables
  (2026-12-07), the cell SWEET / DeepSeek-Coder 6.7B / Python of T2.3 had no metrics (its run
  was still in progress), both for the attack and for the negative control. Its later state is
  not recorded in this repository.
- **`scripts/show_attack_diffs.py` does not start.** Importing
  `bench.attacks.translation_status` before the package `bench.attacks.t2` gives a circular
  import, so the script stops at start-up, also with `--help`. To be fixed in a dedicated commit.
- **Hash seed.** In rare cases the order of the renamed names in `contract._check_functions` and
  of the unknown defect names in `contract.merge_defects` may depend on `PYTHONHASHSEED` (deduced
  from the code; the equivalence tests pass with seeds 1 and 2).
- **Recomputed translation states.** On 950 attacked samples of the re-run (50 per cell), the
  states recomputed from the saved code match the saved ones in 948 cases. The 2 differences
  are Java samples saved as `interface_ok` and recomputed as `syntax_error`; the likely cause
  (deduced, not checked sample by sample) is the prompt that rule D4 prepends to the extracted
  code.
