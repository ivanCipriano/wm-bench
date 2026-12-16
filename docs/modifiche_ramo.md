# Modifiche del ramo `posthoc-multimark` rispetto a `main`

Confronto fra `main` (a64f4ea, 10 novembre 2026, punto di partenza del ramo; `main` non è andato
avanti) e `posthoc-multimark` (3599c30, 3 dicembre 2026): 135 commit, più il commit di
documentazione che aggiorna questa intestazione (la prima versione arrivava a 9740349, 25 novembre,
92 commit; le righe 22–27 aggiungono i commit di codice fra le due). Il benchmark si descrive in
due parti:

- **Benchmark dei cinque metodi** (SWEET, ACW, STONE, PromptMark, MCGMark): `main` a a64f4ea più
  D42 su ACW. Il codice che corrisponde esattamente è **ed59236** (a64f4ea + il submodule
  `third_party/multimark`, non usato dai cinque, + D42).
- **Estensione per il nuovo metodo** (`mcss`, `multimark`): tutto il resto del ramo.

Colonna «Effetto sui cinque metodi»: **nessuno** = stessi valori e stesse celle; **additivo** =
righe di metriche nuove, valori esistenti identici; **comportamento** = un risultato può cambiare.
I valori identici sono verificati dai test di confronto con le metriche registrate prima delle
modifiche comuni (`tests/unit/test_metrics_compat.py`, commit 0d175f5, ADR-017). Le catene dei cinque
metodi (`bench.chains.all_steps`) sono identiche a quelle di `main`: 159 passi con le stesse chiavi,
override e dipendenze; il ramo aggiunge solo i 234 passi di `mcss` e `multimark` e, in coda, i passi di
P7.a (`bench.chains.p7a_steps`, riga 25), che si lanciano solo con `--only`.

## Tabella

| # | Cambiamento | Parte | Effetto sui cinque metodi | Riferimento |
|---|---|---|---|---|
| 1 | ACW: limite di tempo sulle chiamate a Sourcery (lotto 20 min, poi campione per campione 10 min; oltre il limite `FAILED`, `sourcery timeout`) | Benchmark dei cinque metodi | **Comportamento**, solo ACW: i campioni che sforano sono `FAILED` (inserimento non riuscito o rilevazione `FAILED`); i lotti senza campioni lenti sono identici. Caso noto: L3 test, DeepSeek, 2 campioni da 24.717 caratteri | ed59236; `deviations.md` D42; `configs/report/annotations.yaml` |
| 2 | Submodule `third_party/multimark`, ambiente conda `posthoc`, `envs.yaml`, `apply_patches.sh` e `setup_submodules.sh` estesi a multimark (zero patch, `mcss` alias della stessa copia) | Estensione | Nessuno sui dati. `apply_patches.sh` senza argomenti prepara anche `build/patched/multimark` | 0768c4c, 63509a0, 7e9dd46, 3fc2a0f, 96c7abb |
| 3 | Doctor: 9 submodule invece di 8, 7 ambienti invece di 6, copia patchata condivisa per `mcss` | Estensione | Nessuno sui dati; **il doctor fallisce** se manca il submodule `third_party/multimark` o l'interprete `posthoc` (vedi «Avvisi per chi lavora sui cinque metodi») | 7e9dd46, 96c7abb |
| 4 | Provenienza e doctor: comandi git in sola lettura (`--no-optional-locks`) | Estensione (correzione tecnica, vale per tutti) | Nessuno sui dati: `git status` non riscrive più l'indice e non lascia `.git/index.lock` se il job viene ucciso. I manifest registrano anche il submodule e la copia di multimark | 9676777; `src/bench/store/manifest.py` |
| 5 | `KNOWN_METHODS` divisa in `BENCHMARK_METHODS` (i cinque, lista `methods` di default) e `THESIS_METHODS` (`mcss`, `multimark`); adapter, shim, configurazioni e risorse (CPU) dei due metodi | Estensione | Nessuno: la lista di default e le risorse dei cinque non cambiano | 7f8012a, e7a8664; `domain/enums.py`, `configs/resources/default.yaml` |
| 6 | `bits_correct` calcolato dall'adapter (`Detector.bits_correct`) invece che in `detect.py` | Estensione | Nessuno: il default è il codice di prima (MCGMark: `int(score)`) | beff6e6; ADR-017 §1 |
| 7 | Lunghezza del messaggio dall'adapter (`Detector.message_bits`, MCGMark 12) invece della costante `MESSAGE_BITS = 12` in `metrics.py`; metrica nuova `message_accuracy_detected` (esattezza del messaggio sui positivi rilevati) | Estensione | **Additivo**, solo MCGMark: `message_accuracy`, `bit_accuracy`, `embedding_success_rate` identici; riga nuova `message_accuracy_detected` nelle celle di metriche calcolate da 31743b0 in poi | 31743b0; ADR-017 §2 |
| 8 | Capacità anche sulle celle attaccate dei metodi multi-bit; `wrong_attribution_rate_<nome>` per i punteggi con registro di esche | Estensione | **Additivo**, solo MCGMark: nelle celle attaccate calcolate da ac86d80 in poi si aggiungono `message_accuracy`, `bit_accuracy`, `embedding_success_rate`, `message_accuracy_detected`. `wrong_attribution_rate_*` non si emette per nessuno dei cinque (nessun `best_<nome>` in `extra`) | ac86d80; ADR-017 §3 |
| 9 | `conditional_preservation` per ogni metodo post-hoc (`CodeEmbedder`) invece che per `method == "acw"` | Estensione | Nessuno: fra i cinque l'unico `CodeEmbedder` è ACW, valore identico | 3c8ac79; ADR-017 §4 |
| 10 | Sweep dell'HPO (`hpo.grid`): `metrics` per ogni candidato su dev; celle attaccate di dev nello sweep (`attack`, `execute`, `detect`, `metrics`), con il punto di default che diventa la cella di default; impercettibilità di dev per candidato | Estensione | Nessuno senza `hpo.grid`. Con `hpo.grid` su celle **attaccate di dev** il punto di default avrebbe la chiave della cella di default invece di quella con l'hash (per i cinque non è mai stato lanciato) | bd08748, a3b0455, ede6e88; ADR-017 §5–§7 |
| 11 | Opzioni nuove `hpo.points`, `attack_points`, `posthoc_datasets` | Estensione | Nessuno: default `null` = comportamento di prima | e52aef1, c3ebf6f; ADR-019 §5 |
| 12 | Attacco nuovo T1.6 (nomi in snake_case) | Estensione | Nessuno: non gira sui cinque (decisione dell'utente, P6) | cd0f98c; ADR-018 |
| 13 | Attacco nuovo T2.5 (diluizione con funzioni umane) e fase `function_pools`; caricamento delle raccolte degli attacchi rifattorizzato (`load_attack_pools`, `read_pools` in `check_attacks_canonical.py`) | Estensione | Nessuno: commenti e nomi si leggono come prima; la raccolta di funzioni è vuota per gli attacchi che non la chiedono. T2.5 non gira sui cinque | e52aef1 |
| 14 | Congelamento dei post-hoc senza `tune` (registro `configs/freeze/posthoc.yaml`, più configurazioni per (modello, linguaggio)); campi nuovi di `FreezeRecord` (`library_commit`, `library_patches_sha256`, `files_sha256`, `aggregated_sha256`, `label`) | Estensione | Nessuno: i campi nuovi hanno un default e i record dei cinque restano validi; `FreezeRecord.cell(modello, linguaggio)` restituisce la stessa cella di prima | c3ebf6f; ADR-019 §2 |
| 15 | Controllo sulla parte di test (`CellPlanner._posthoc`, `posthoc_freeze.plan_cells`) | Estensione | Nessuno: vale solo per `mcss` e `multimark`. Per i cinque resta la falla di `_selected` con `hpo.grid` sul test (documentata, non corretta per decisione dell'utente; nessun lancio del genere risulta dai log) | c3ebf6f; ADR-019 §3; `deviations.md` voce P6 |
| 16 | `metrics` sul test: scelta della cella congelata per `config_hash` quando il record ha più configurazioni; seconda chiave (`detect_k2`, `calibrate_k2`, `metrics_remark`) per configurazione | Estensione | Nessuno: con una sola configurazione per (modello, linguaggio) si prende l'unica cella, come prima; stessi controlli (soglia definitiva, `config_hash`, sha256 della soglia) | c3ebf6f; ADR-019 §2, §4 |
| 17 | Script: `report_metrics.py` (`--config`, soglia teorica `score >= 2`), `estimate_closing_cost.py --methods`, `check_test.py` e `freeze_method.py` estesi ai post-hoc, `report_aggregated.py`, `run_p6.sh` | Estensione | Nessuno: per i cinque gli script si comportano come prima (il rifiuto del repository «sporco» in `freeze_method.py` vale solo per i post-hoc) | b499905, c3ebf6f, 60c6a9d |
| 18 | Catene: passi di test di `mcss` e `multimark` (fermi fino al congelamento) | Estensione | Nessuno: i 159 passi dei cinque sono identici (verificato confrontando `all_steps` di a64f4ea e del ramo) | c3ebf6f |
| 19 | Report della tesi (28 novembre 2026): `scripts/report.py --with-p7a` (T1.6 e T2.5 di ACW, STONE e MCGMark su L1 e L2 in `metrics_long` e nella tabella `attacks_P7a`) e `--with-capacity` (colonne `message_accuracy`, `bit_accuracy`, `message_accuracy_detected` nelle tabelle degli attacchi, solo MCGMark; curve `capacity_by_sites_mcgmark_<livello>` con fasce a giri 1–23, 24–47, 48–95, 96+ e `capacity_by_loc_mcgmark_<livello>`); guardia: una cartella `--out` esistente si rifiuta; fasce e tabella della cella spostate da `scripts/report_capacity.py` a `bench.metrics.capacity_bands` | Estensione (report) | Nessuno sui dati; senza le opzioni il report è lo stesso byte per byte (test) | 075b7eb, e8aa553, 48df67f (figure) |
| 20 | Esperimento P7.b (2 dicembre 2026): `scripts/human_code_experiment.py` marca con `mcss` e `multimark` (configurazioni e soglie congelate di P6) il codice umano del test usato da P6 come `neg_human` (L1, L2, L3 ClassEval), due viste per modello, FPR letto dalla rilevazione di P6, Pass@1 degli originali e ΔPass@1 accoppiato; sbatch `scripts/cluster/human_code_experiment.sh` (un job per livello, `WMB_WRITE_ROOT` sull'area `$WMB/p7b_human_code/`) | Estensione (script nuovo) | Nessuno: script a sé, legge lo store e scrive solo nella sua area; codice comune invariato | 866a18f, 19fe0f9 (L3 solo ClassEval), c9d738e (ambiente di esecuzione per livello, `sandbox_l3`); ADR-018 §6; `docs/deviations.md` (P7.b); `tests/unit/test_human_code_experiment.py` |
| 21 | Ispezioni in sola lettura di P7.b (3 dicembre 2026): `scripts/p7b_inspect.py` (classi di ClassEval rotte, item di L2, punteggi di prudent, `bit_accuracy`; riesegue con gli executor delle celle e scrive solo in `$WMB/p7b_inspect/`), `scripts/p7b_inspect_p6_delta.py` (rotti e riparati del codice generato di P6, ΔPass@1 ricalcolato) e `scripts/p7b_inspect_breaks.py` (codenet/p03157 e ClassEval_35 per intero, durate di P6, `check_renaming`) | Estensione (script nuovi) | Nessuno: leggono lo store; nessuna cella né log esistente cambia | dcbbc16, 410a17b, 2c01e70; `tests/unit/test_p7b_inspect*.py` |
| 22 | Report del test esteso ai post-hoc (26 novembre 2026): `scripts/check_attacks.py` (`--level`, punti scelti), `scripts/check_m12.py` e `src/bench/report.py` (`--with-posthoc`, colonna `label` per più configurazioni per modello e linguaggio) | Estensione (report) | Nessuno: senza `--with-posthoc` il report dei cinque metodi è invariato | 7a12a0e; `docs/deviations.md` (P6, «Report del test esteso ai post-hoc») |
| 23 | T3.1 dei post-hoc multi-bit: inserimento `PARTIAL` contato come riuscito nella ri-marcatura (prima `TOOL_ERROR` su quasi tutto il test); `scripts/set_aside_t3_1_posthoc.py` mette da parte i risultati vecchi (v1, poi anche rilevazione e metriche della v2 con `--stage detect`) | Estensione (correzione dopo il congelamento) | Nessuno: ACW, hash degli attacchi e file congelati invariati | 6695985, 862781c; `docs/deviations.md` (P6, T3.1 rilanciato) |
| 24 | Esempi di codice per la tesi dal test: `scripts/report_attack_examples.py` (marchio e 16 punti d'attacco, scelta fissata da seme e lunghezza, Markdown e LaTeX) | Estensione (report) | Nessuno: sola lettura | b73170c |
| 25 | Catene di P7.a: T1.6 e T2.5 su L1 e L2 test, solo python, per ACW, STONE e MCGMark (`bench.chains.p7a_steps`, in coda, solo con `--only`; ACW anche ridotta); `check_attacks.py --level L2` per P7.a; `estimate_closing_cost.py` con la regola delle risorse per metodo e `--only` | Benchmark dei cinque metodi (celle nuove) | **Additivo**, solo ACW, STONE e MCGMark: celle d'attacco nuove sul test; i 393 passi di prima e le celle esistenti sono identici | cf19aa3; ADR-018 §5; `docs/deviations.md` (P7.a) |
| 26 | Catene più robuste: nessun invio dietro un passo `FAILED` (`DEP_FAILED`, job in attesa cancellati), cancellazioni per dipendenza senza tentativo consumato, timeout dei comandi SLURM (`SubmitTimeout`), stato salvato anche a giro interrotto, avviso sul token di Sourcery oltre 12 giorni | Estensione (correzione tecnica, vale per tutti) | Nessuno sui dati: cambia solo come il ciclo delle catene invia e si ferma | 301ef4b; `docs/deviations.md` (P7.a, «Catene: niente invii dietro un passo fallito») |
| 27 | Comandi del cluster per i test e il report della tesi in `scripts/cluster/` (`test_report_p7.sh`, `report_tesi_v2.sh`) | Estensione (script) | Nessuno | 8aabf65 |
| 28 | P8 (10 dicembre 2026): sei metodi nuovi `multimark_m4` … `multimark_m24` (`P8_METHODS` in `KNOWN_METHODS`, sei voci in `methods_catalog`, risorse CPU), copia `build/patched/multimark_p8` (b2b6c18 + `patches/multimark_p8`, `apply_patches.sh multimark_p8`), ramo di P8 della fase `freeze` (`_run_p8`, solo per `P8_METHODS`), controllo della copia `multimark_p8` nel doctor non bloccante (`PatchedCopiesCheck`), script `p8_freeze.py`, `p8_check_m24.py`, `p8_plan_snapshot.py`, `p8_copy_check.py` | Estensione | Nessuno: `methods` di default invariato, celle pianificate e hash dei metodi esistenti identici prima e dopo (`p8_plan_snapshot.py`); `bench doctor`: righe ed exit code dei metodi esistenti come a b0ecb03, i sei metodi di P8 danno WARN se la copia `multimark_p8` manca o è vecchia e nessuno di loro è richiesto (FAIL solo con `methods=[multimark_m*]`), quindi chi non usa P8 non deve lanciare `apply_patches.sh multimark_p8` | ADR-020; `docs/deviations.md` voce P8 |

## Avvisi per chi lavora sui cinque metodi

- **Doctor:** dopo il passaggio al ramo servono `git submodule update --init third_party/multimark`
  e `bash scripts/apply_patches.sh multimark`, altrimenti il doctor segnala il submodule e la copia
  mancanti; l'interprete dell'ambiente `posthoc` va trovato al percorso di `configs/envs/envs.yaml`.
- **Metriche di MCGMark:** le celle calcolate prima del 16 novembre 2026 (31743b0, ac86d80) non hanno
  `message_accuracy_detected` né la capacità sulle celle attaccate; quelle calcolate dopo sì. I valori
  delle metriche che esistevano già sono identici. Le tabelle del report possono quindi avere righe in
  più per alcune celle di MCGMark e non per altre, finché la fase `metrics` non si rifà.
  **Rifatta il 28 novembre 2026** sulle 98 celle di test della configurazione congelata (sezione
  «Ricalcolo delle metriche di MCGMark» qui sotto): le tabelle di MCGMark non sono più miste.
- **ACW con D42:** i campioni `sourcery timeout` si riportano per livello, modello e insieme quando
  ACW su L3 è finito (D42).
- **Provenienza:** i manifest scritti dal ramo hanno `repo_commit` di `posthoc-multimark`; per le fasi
  dei cinque metodi il codice usato è equivalente a ed59236 salvo le righe additive dei punti 7 e 8.
- **Opzioni nuove** (`hpo.points`, `attack_points`, `posthoc_datasets`): non servono ai cinque; con il
  default `null` non cambiano niente.

## Ricalcolo delle metriche di MCGMark (28 novembre 2026)

Risultati dei cinque metodi ricalcolati sul ramo; il codice è quello della tabella (punti 7 e 8,
ADR-017), nessun commit di codice nuovo.

- **Perché.** Le metriche di test di MCGMark di M10 e M11 (fino al 5 novembre) non avevano
  `message_accuracy_detected` né la capacità sulle celle con attacco; quelle di P7.a (T1.6, T2.5,
  calcolate sul ramo) sì. La tesi riporta la capacità sotto attacco di MCGMark, quindi le tabelle
  non potevano restare miste.
- **Cosa.** Solo la fase `metrics` con `force=true`, `methods=[mcgmark]`, `splits=[test]`,
  `languages=[python]`, `detection.threshold_levels=[L1,L2]`, configurazione congelata e4a6d39
  (Qwen `697c5eb78b23`, DeepSeek `6c30ca18a68e`). Tre invii, 98 celle (dry run: 6, 52, 40):
  - senza attacco, L1, L2 e L3: 6 celle;
  - L1 con T1.1, T1.2, T1.3, T1.4, T1.5, T2.1, T2.2, T2.4, T3.1, T4.1: 52 celle;
  - L2 e L3 con T2.4k: 40 celle.
- **Cosa non si è toccato.** Calibrazione, scelta, congelamento, rilevazioni ed esecuzioni (solo
  letti). Non ricalcolate: le celle di P7.a (avevano già le righe nuove), `metrics_remark` di T3.1
  (k2) e `metrics_attack_control` di T2.2 (D34): queste due fasi non calcolano metriche di capacità,
  quindi un ricalcolo non aggiungerebbe niente.
- **Copia di sicurezza.** `$WMB/backup_metrics_mcgmark_20261128`, creata alle 11:26:05: tutte le
  cartelle `mcgmark` sotto `metrics_L1L2/` (anche `attacked/`, `attack_control/` e `remark/`), 312
  file nello store e 312 nella copia. Il comando di `docs/handoff.md` §3.2 (`cp -a
  metrics_L1L2/mcgmark`) avrebbe copiato solo le 6 celle senza attacco: le celle con attacco stanno in
  `metrics_L1L2/attacked/<attacco>/<hash>/mcgmark/`. È stato usato il comando corretto.
- **Job SLURM** (tutti `COMPLETED`, account di Ivan): 829062 (T2.4k, partito alle 11:26:34, dopo
  la copia), 829066, 829067 e 829068 (le celle senza attacco e gli attacchi di L1), 829069.
  **Doppio invio di T2.4k:** 829069 è un secondo invio delle stesse 40 celle di T2.4k, partito alle
  11:37:16, dopo la fine di 829062 (nessuna sovrapposizione). Con `force=true` ha riscritto le 40
  celle già riscritte da 829062; i valori finali sono quelli di 829069 e il controllo v2 li trova
  identici a quelli di prima per le metriche che esistevano già.
- **Controlli.**
  - `$WMB/logs/mcgmark_metrics_recompute_check.txt` (11:26:38): **non valido**. È stato lanciato
    prima della fine dei job, quindi ha letto celle non ancora riscritte o in corso di
    riscrittura. Resta nei log com'è e non si usa.
  - `$WMB/logs/mcgmark_metrics_recompute_check_v2.txt`: controllo valido, a job finiti. 156 file di
    metriche confrontati con la copia, **0 valori cambiati**; `message_accuracy_detected` nuova in
    98 file (6 + 52 + 40); `message_accuracy`, `bit_accuracy` ed `embedding_success_rate` nuove in
    92 file (le celle con attacco).
- **Effetto.** Additivo: stesse celle, stessi percorsi, valori esistenti identici, righe nuove.
  I manifest delle 98 celle hanno ora il `repo_commit` del ramo (`docs/provenienza_risultati.md`).

## Test del report (28 novembre 2026)

- **075b7eb**, log `$WMB/logs/P7_report_tests_075b7eb.txt.tmp`. Il log è rimasto `.tmp` per la
  guardia del comando (exit 1: il file prende il nome definitivo solo se tutto passa) e non si
  rinomina: vale con questo nome. Esito: `ruff check` e `ruff format --check` puliti sui 6 file
  toccati; `mypy --strict` pulito (134 file); `pytest tests/unit` 1029 passati, 1 saltato,
  **1 fallito**: `test_attack_tools.py::test_external_tools[T1.2-javascript-eslint]`, che non
  riguarda il report (nessun file degli attacchi è cambiato fra 5d9184b e 075b7eb) ed è un
  difetto preesistente di T1.2 su JavaScript: con ESLint 9.14 e le regole `recommended` nessuna
  correzione si applica (anche sulle 164 canoniche, `M10_canonical_attacks.txt`: UNCHANGED
  164/164). Inoltre 16 `DeprecationWarning` di NumPy da matplotlib in `test_report.py`.
- **e8aa553**: barre d'errore passate come liste (niente avviso con una sola barra) e un test
  con gli avvisi trattati come errori. **Correzione:** qui era scritto «log atteso
  `P7_report_tests_e8aa553.txt`», ma i test sono stati lanciati dopo i commit 7fba4f2
  (annotazione R6) e 6350759 (documenti), quindi il log porta il nome di 6350759 (sotto). Un log
  con il nome di e8aa553 non esiste.
- **6350759** (codice uguale a 7fba4f2), log `$WMB/logs/P7_report_tests_6350759.txt`: tutto
  passato, exit 0, log con il nome definitivo. Il comando
  (`scripts/cluster/test_report_p7.sh`) lancia ruff e `mypy --strict`, i test del report con i
  `DeprecationWarning` trattati come errori e `pytest tests/unit` con un solo test deselezionato,
  `test_external_tools[T1.2-javascript-eslint]` (difetto noto, R6 di `docs/results_notes.md`),
  eseguito a parte e riportato senza contare nell'esito.

## Report della tesi e confronto con lo zip dell'account di Simone (28 novembre 2026)

- **Report:** `$WMB/report_tesi_20261128`, da `scripts/report.py --with-p7a --with-capacity` a
  6350759, dopo il ricalcolo delle metriche di MCGMark.
- **Confronto** di `tables/metrics_long.csv` con quello dello zip dell'account di Simone (report
  dei cinque metodi prima di P7.a e del ricalcolo), con
  `scripts/confronta_metrics_long.py` (lanciato da `docs/da_lanciare/`, committato in e84d544); output in
  `docs/milestone_logs/P7_confronto_zip_simone.txt`.
  - **Righe comuni: 9.850, 0 valori diversi** (`value`, `ci_low`, `ci_high`, `n`). Anche `source`,
    `ci_method` e `contamination_risk` sono identiche; `deviations` cambia solo su 18 righe (SWEET,
    T1.2, JavaScript, 2 modelli × 9 metriche: `D9,D19,D31` → `D9,D19,D31,R6`). Nessuna riga dello
    zip manca nel report nuovo.
  - **Righe solo nel report nuovo: 1.034, tutte attese.** P7.a (T1.6 e T2.5 su L1 e L2, 20 righe
    per metrica e metodo): ACW 180 (9 metriche delle celle con attacco), STONE 220 (le stesse più
    `tpr_at_fpr_z_official` e `auroc_z_official`), MCGMark 260 (le stesse 9 più le 4 di
    capacità). Capacità di MCGMark sulle 98 celle ricalcolate: `message_accuracy_detected` 98
    (6 senza attacco, 52 attacchi di L1, 40 di T2.4k), `message_accuracy`, `bit_accuracy` ed
    `embedding_success_rate` 92 ciascuna (le celle con attacco). Totale 660 + 374 = 1.034; niente
    per SWEET e PromptMark, niente di P7.a su L3.

## Report finale per la tesi (29 novembre 2026)

- **Report finale:** `$WMB/report_tesi_20261128_v2`, da `scripts/report.py --with-p7a
  --with-capacity` a 24d349b (`scripts/cluster/report_tesi_v2.sh`); log
  `$WMB/logs/P7_report_tesi_20261128_v2.txt`, exit 0. È il report da usare nella tesi;
  `$WMB/report_tesi_20261128` resta com'è (non cancellato né sovrascritto).
- **Differenze dal primo report: solo le figure** (48df67f: un pannello per metodo, colore per
  modello, tratto o simbolo per linguaggio, legenda fuori dai pannelli; `n` sopra ogni punto delle
  curve di capacità). Confronto di `tables/metrics_long.csv` fra `report_tesi_20261128` e `_v2` con
  `scripts/confronta_metrics_long.py`: 10.884 righe in entrambi, **0 differenze**.
- **Test di 24d349b passati:** `$WMB/logs/P7_report_tests_24d349b.txt` (stesso comando di prima,
  `scripts/cluster/test_report_p7.sh`, con `test_external_tools[T1.2-javascript-eslint]`
  deselezionato e riportato a parte, R6).
- **Da sistemare più avanti, in un unico giro** (solo figure, i dati non cambiano):
  - curve di capacità (`capacity_by_{sites,loc}_mcgmark_<livello>`): le etichette `n` dei due
    modelli si sovrappongono ancora in alcuni punti;
  - `tpr_vs_intensity_<attacco>`: la scala dell'asse x è diversa fra i pannelli dei metodi, quindi
    i pannelli non si confrontano a colpo d'occhio (serve un asse x condiviso).

## P7.b: codice umano marcato con i post-hoc (2 dicembre 2026)

- **Cosa:** `scripts/human_code_experiment.py` (riga 20 della tabella; ADR-018 §6). Per ogni
  configurazione congelata e modello marca il codice umano del test con il messaggio di quel
  modello, lo rileva con la sua soglia L1+L2 e lo esegue con gli executor delle celle.
- **Uscite:** `$WMB/p7b_human_code/` (tabelle per vista, non committate); log in
  `docs/milestone_logs/`: `P7b_dry_run.txt` (controlli e piano, nessuna scrittura),
  `P7b_human_code_L1.txt`, `P7b_human_code_L2.txt`, `P7b_human_code_L3.txt`. La prova su 20 item
  per livello va in un'area separata (`$WMB/p7b_human_code_trial/`) e non si committa.
- **Stato:** chiusa il 3 dicembre 2026. Commit di codice 866a18f, 19fe0f9, c9d738e (esperimento) e dcbbc16, 410a17b, 2c01e70 (ispezioni, riga 21); log committati dall'utente in ea396ac, f6f703b, 7e5fe3c, 82bf90d, 83f4462. Esito in `docs/deviations.md` (voce P7.b, «Esito», e rettifica del ΔPass@1 di P6 nella voce P6); log validi elencati in ADR-018 §6.
- **Prova a vuoto v1 da non usare:** `P7b_dry_run.txt` (v1, HEAD 866a18f) ha L3 sbagliato: prendeva tutti i 22.267 nativi di test di L3 (ClassEval 94 + CodeSearchNet 22.173) invece delle sole canoniche di ClassEval, e la riga «ClassEval count» contava tutto L3. Corretto nel commit successivo (L3 = solo `dataset == classeval`, controllo dei `sample_id` contro il sottoinsieme ClassEval della rilevazione `neg_human` di P6, test `test_l3_only_classeval`). Vale `P7b_dry_run_v2.txt`; il file v1 resta com'è.
- **L3 v1: Pass@1 non valido.** `P7b_human_code_L3.txt` (v1, area `$WMB/p7b_human_code/L3`) ha eseguito ClassEval con l'immagine di L1/L2 invece di `sandbox_l3` (lo script non applicava l'override dell'immagine che le catene danno alle celle di L3): 8 originali identici alle canoniche falliscono per pacchetti mancanti (`P7b_classeval_originals_check.txt`). Per Pass@1 e ΔPass@1 di L3 vale la v2 (`$WMB/p7b_human_code_v2/`, `P7b_human_code_L3_v2.txt`); TPR, FPR, inserimento e capacità della v1 restano validi (non dipendono dall'esecuzione; la v2 li confronta con la v1). Correzione: configurazione per livello con gli stessi override delle catene, controllo che l'immagine sia quella delle canoniche dello store e STOP se un originale identico alla canonica fallisce mentre la canonica passa. Log e area della v1 restano come sono.

## P8: lunghezza del messaggio dei post-hoc (10 dicembre 2026)

- **Cosa:** riga 28 della tabella; ADR-020. Sei metodi, uno per m ∈ {4, 8, 12, 16, 20, 24}, con
  p = 2, 4, 6, 8 bit di controllo; B e D con e senza nomi (22 configurazioni della campagna più B e
  D con i nomi a 24 bit per il controllo, che hanno gli hash di P6). Libreria: copia separata
  `build/patched/multimark_p8` (submodule b2b6c18 + 15 patch fino a 3ffc8ff); il submodule e la
  copia di P6 non cambiano.
- **Fasi:** 0 prova a vuoto (copia, test della libreria nell'ambiente `posthoc`, suite unitaria,
  snapshot delle celle prima e dopo, `bench submit --dry-run`); 1 controllo a 24 bit su L1 test
  (`p8_check_m24.py`, se fallisce ci si ferma); 2 sviluppo L1+L2 e calibrazione, poi
  `p8_freeze.py`; 3 test pulito; 4 attacchi; 5 report (`report_p8.py`).
- **Uscite:** celle nuove nello store sotto i nomi `multimark_m*`; record `freeze/multimark_mX.json`;
  report in `$WMB/p8_message_length/`; log in `docs/milestone_logs/P8_*.txt`.
- **Stato:** codice e test pronti il 10 dicembre 2026 (ed9a6be … 6289131); fase 0 passata con la v3 e fase 1 (controllo a 24 bit) passata il 10 dicembre 2026; fase 2 (sviluppo L1+L2, calibrazione, congelamento) passata il 10 dicembre 2026; fase 3 (test senza attacco, L1, L2, L3) passata il 12 dicembre 2026, dopo la correzione di `metrics` dell'11 dicembre 2026 (voci sotto); fase 4 (attacchi, L1, L2, L3) passata il 15 dicembre 2026, dopo l'estensione della correzione ad attack, execute e detect del 12 dicembre 2026 (voci sotto); fase 5 (report, `scripts/report_p8.py`) passata il 15 dicembre 2026. **P8 è chiuso dal lato degli esperimenti** (conclusioni in ADR-020, «Chiusura di P8»).
- **Fase 0, tentativi superati (10 dicembre 2026).** Il primo blocco (con fetch e merge da b0ecb03) si
  è fermato alla prima guardia («HEAD is 6289131, expected b0ecb03»: il pull era già stato fatto e il
  cluster partiva da 61d9a8b) senza creare nulla. La v1 (senza merge; area
  `$WMB/p8_message_length/phase0`, log incompleto `$WMB/logs/P8_phase0_6289131.txt.tmp`, diagnosi in
  `phase0/diag_golden/`) si è fermata ai test della libreria nell'ambiente `posthoc`: golden +
  `parity_bits` 1 fallito e 29 passati; tutti i test tranne la demo 1 fallito, 835 passati, 1 saltato.
  Il fallimento è sempre `test_golden_embed_detect`, caso `mcss|codenet/p02911/python/s079035776`,
  solo in `detect_original`, solo il campo `score`: 0.16272729749769965 (JSON prodotto sul PC,
  Python 3.13) contro 0.16272729749769987 (cluster, `posthoc`, Python 3.11), differenza relativa
  1,4e-15; marcatura e rilevazione sul codice marcato identiche; stessa differenza con
  `PYTHONHASHSEED` libero, 0 e 123. È un arrotondamento dell'ultima cifra dovuto all'ambiente, non al
  codice. Demo, riportata a parte: 2 falliti (`test_cli_demo_attacks`, T1.2: `ruff` non c'è in
  `posthoc`), 1 saltato (streamlit). Area, log e diagnosi della v1 restano come sono; la copia
  `build/patched/multimark_p8` fatta dalla v1 è rifatta dalla v3 (`apply_patches.sh multimark_p8`).
  La v2 (area `$WMB/p8_message_length/phase0_v2`, log incompleto
  `$WMB/logs/P8_phase0_v2_6289131.txt.tmp`; `test_golden_embed_detect.py` escluso da pytest e
  sostituito dal confronto con tolleranza sui float, ADR-020, «Verifiche») è stata interrotta a mano
  (Ctrl+C) nella sezione 2, con `srun` della foto «prima» in attesa di risorse, senza [STOP]: la
  sezione 2 scrive solo nell'area, quindi repository, copia di P6 e copia di P8 non sono stati
  toccati. Area e log della v2 restano come sono. Vale la v3 (area `phase0_v3`, log
  `P8_phase0_v3_6289131.txt`, copia in `docs/milestone_logs/P8_phase0_v3.txt`), identica alla v2
  tranne nomi, intestazione e riga del risultato.
- **Fase 0 v3: PASSATA (10 dicembre 2026, `docs/milestone_logs/P8_phase0_v3.txt`).** In sintesi:
  v1 fallita sul golden per l'arrotondamento dell'ultima cifra di un float, v2 interrotta a mano,
  v3 passata. Copia P8 rifatta e uguale a `tree_3ffc8ff.txt` (86 file); test della libreria in
  `posthoc` (Python 3.11.18): `parity_bits` 27 passati; golden MATCH, con 268 float confrontati e
  uno solo diverso entro la tolleranza (lo stesso score della v1, differenza relativa 1,365e-15) e
  nessuna differenza non float; gli altri test 833 passati e 1 saltato (modello neurale non
  impostato); demo a parte, 2 falliti (`ruff` assente in `posthoc`) e 1 saltato (streamlit). In
  wm-bench: ruff e mypy puliti, test di P8 31 passati senza salti, `tests/unit` 1111 passati e
  1 saltato (`test_external_tools[T1.2-javascript-eslint]`, già noto, a parte). Celle pianificate
  dei metodi esistenti identiche prima (b0ecb03) e dopo (6289131) in 10 insiemi su 10.
  `method=mcss` e `method=multimark` hanno 9 fasi in errore sia prima sia dopo, con lo stesso testo:
  l'insieme usa i quattro linguaggi di default su sviluppo e test, il congelamento di P6 ha solo
  celle Python, quindi `plan_cells` rifiuta le celle Java, C++ e JavaScript delle fasi che le
  pianificano (testo degli errori in `phase0_v3/plan_before.json` e `plan_after.json`). Fa parte
  della foto ed è voluto; con
  `languages=[python]` (`posthoc_test`) gli errori sono 0. Prove a vuoto: 4 celle per la fase 1 e
  88 per lo sviluppo. Guardia di P6 e copia di P6 invariate.
- **Fase 1: PASSATA (10 dicembre 2026, `docs/milestone_logs/P8_phase1_submit.txt` e
  `P8_phase1_check_m24.txt`, HEAD 49140c7).** `multimark_m24` B_names (e52b040770df) e D_names
  (3fed1f1c1e24) su L1 test Python, entrambi i modelli: 2 job di watermark e 2 di detect (afterany),
  tutti COMPLETED con exit 0:0; uscite complete (4/4 e 4/4); copia di P6 (impronta f204ef4b…) e copia
  di P8 (`tree_3ffc8ff.txt`, 86 file) invariate; `config_hash` uguali con le due librerie. Per ognuna
  delle 4 celle (configurazione × modello) `p8_check_m24.py` dà IDENTICAL su codice marcato (2676
  campioni, sha256 del codice uguale), rilevazione dei positivi (2676) e di `neg_human` (928), con
  tutti i campi ed `extra`, e sulle decisioni con la soglia di P6; nessun campione presente in una
  sola cella. La libreria di P8 con `parity_bits` omesso rifà P6 esattamente: P8 può proseguire.
- **Fase 2: PASSATA (10 dicembre 2026, `docs/milestone_logs/P8_phase2a_submit_A.txt`,
  `P8_phase2a_submit_B.txt`, `P8_phase2a_check.txt`, `P8_phase2b_freeze.txt`; HEAD 35d407f).**
  Sviluppo L1+L2 Python in due gruppi di invii (A: watermark e detect di m4…m20, 10 job; B:
  watermark e detect di m24 con `hpo.points` e calibrate dei sei metodi, 8 job): 18 job COMPLETED
  con exit 0:0; 88 celle di watermark e 88 di detect complete; 44 soglie L1+L2 all'1% di FPR
  (22 configurazioni × 2 modelli), nessuna mancante, provvisoria, `underpowered` o irraggiungibile,
  FPR di sviluppo tra 0,40% e 1,00% su 2000 negativi. Negativi di sviluppo falliti (punteggio
  minimo, `n_failed_negatives`, uguali per i due modelli e per ogni m): 837 (B_nonames) e 824
  (D_nonames) su 2000, circa il 42%, nelle configurazioni senza nomi; 422 (21%) per B_names e 79
  (4%) per D_names. FPR di sviluppo per parte alla soglia: sopra l'1% in 59 casi su 132
  (39 sui nativi di L2, 19 sui nativi di L1, 1 sull'integrazione), fino al 4,8% sui nativi di L2
  (12/250: m8 D_nonames DeepSeek, m24 D_nonames Qwen) e al 2,4% sui nativi di L1 (5/210); l'FPR
  combinato resta ≤ 1% perché l'integrazione (1540 negativi) pesa di più. Soglie di B_names e
  D_names a m < 24 diverse da quelle di P6 (hash diversi). Congelamento (`p8_freeze.py`, nodo di
  login): 6 record `freeze/multimark_m*.json` (commit 35d407f, non sporco; libreria b2b6c18 +
  patch di P8), 22 hash distinti, 44 celle con soglia e sha256 uguali ai file delle soglie; i 28
  file di `freeze/` di prima invariati (compresi `multimark.json` e `mcss.json` di P6); copia di P6
  invariata.
- **Fase 3, correzione di `metrics` prima del lancio (11 dicembre 2026).** Il blocco 1
  (`p8_phase3_1_m4.sh`, HEAD bcded7f) si è fermato nei controlli, senza scrivere né inviare nulla:
  `metrics` sul test di `multimark_m4` pianificava 4 celle L1+L2 invece di 16. Causa:
  `MetricsStage.sweep_cell` escludeva il test dallo sweep (ADR-017 §5), quindi con
  `hpo.grid=multimark_mX` le celle di metrics restavano senza hash, con il default del metodo (non
  congelato), e `_check_test` le avrebbe rifiutate. Correzione: `sweep_cell` vale anche sul test
  per i soli `P8_METHODS` (ADR-020 §7, `docs/deviations.md` voce P8); test unitari in
  `tests/unit/test_p8_freeze.py`. Verificato prima: nessun controllo confronta il commit del
  record di congelamento (35d407f) con l'HEAD; `_check_test` usa la soglia del `config_hash` della
  cella. Il blocco 1 nuovo confronta la foto della pianificazione dei metodi esistenti
  (`phase3/plan_check.json`) con quella della fase 0 (`phase0_v3/plan_after.json`). I blocchi v1
  restano fuori dal repository, in `p8_blocchi/superati_v1/`.
- **Fase 3: PASSATA (12 dicembre 2026, `docs/milestone_logs/P8_phase3_m4.txt` … `_m24.txt` e
  `P8_phase3_check.txt`; HEAD 9dfbc12).** Sei blocchi, uno per m (L1+L2 e L3 ClassEval: watermark,
  execute e detect, metrics), 48 job COMPLETED con exit 0:0; tutte le uscite complete (16 + 8 celle
  per fase a m4…m20, 8 + 4 a m24); foto della pianificazione dei metodi esistenti
  (`phase3/plan_check.json`) identica alla fase 0 in tutti gli insiemi; copie di P6 e P8 e record
  di congelamento invariati. Tabella in `P8_phase3_check.txt` (TSV
  `$WMB/p8_message_length/phase3/summary_clean_test.tsv`): 132 righe di P8 e 12 di P6. TPR
  indipendente da m salvo le differenze dovute alle soglie; `message_accuracy`, `bit_accuracy` e
  quota OK crescono al calare di m (D_names: quota OK 44–96% a m4, 0–22% a m24); senza nomi TPR
  molto più bassa e 38–42% di FAILED su L1 (con i nomi 22–34% B_names, sotto l'1% D_names); FPR sui
  negativi umani del test sopra l'1% in 65 righe su 132, fino al 3,1% su L2 (m16 D_nonames Qwen);
  ΔPass@1 zero ovunque tranne su L3 DeepSeek, da −0,18 a +0,73 punti (da verificare).
- **Fase 4, estensione della correzione prima del lancio (12 dicembre 2026).** Preparando gli
  attacchi, una prova di pianificazione locale ha mostrato che con `hpo.grid` le celle di test con
  attacco di attack, execute (`source=attacked`) e detect restavano senza hash (4 invece di 16 per
  punto su L1+L2 in `multimark_m4`), mentre metrics si espandeva già con 9dfbc12. Correzione:
  `sweep_cell` delle tre fasi vale anche sul test per i soli `P8_METHODS` (ADR-020 §7,
  `docs/deviations.md` voce P8); test in `tests/unit/test_p8_attack_cells.py` (celle uguali nelle
  quattro fasi, uscite e ripresa separate per configurazione, m24 senza B_names e D_names, altri
  metodi invariati, P6 ancora rifiutato). Il blocco 1 della fase 4 confronta di nuovo la foto della
  pianificazione dei metodi esistenti con quella della fase 0.
- **Fase 4: PASSATA (15 dicembre 2026, `docs/milestone_logs/P8_phase4_m4.txt` … `_m24.txt` e
  `P8_phase4_check.txt`; HEAD 23c346d).** Sei blocchi, uno per m (L1+L2 con gli otto punti di P6,
  L3 con T1.4 natural, T1.6 convert e T2.5 n = 2 around: attack, execute, detect, metrics), 58 job
  COMPLETED con exit 0:0; uscite complete (128 + 24 celle per fase a m4…m20, 64 + 12 a m24); copie
  di P6 e P8, record di congelamento e immagine di L3 invariati. Tabella in `P8_phase4_check.txt`
  (TSV `$WMB/p8_message_length/phase4/summary_attacks_test.tsv`): 836 righe di P8 e le 76 di P6
  (m = 24 con i nomi), tutte presenti. In sintesi:
  - senza nomi ΔTPR = 0 sotto T1.4 (natural e random, |ΔTPR| ≤ 0,004) e quasi zero sotto T4.1
    (≤ 0,03), perché senza nomi i siti dei nomi non portano il messaggio; T1.6 convert lascia la TPR
    invariata in tutte le configurazioni (al più −0,05 con i nomi su L2);
  - sotto T1.4 natural la versione senza nomi supera quella con i nomi su L1 (TPR 0,10–0,16 contro
    0,04–0,09) e su L3 (0,46–0,55 contro 0,15–0,37), ma non su L2 (0,26–0,42 contro 0,36–0,64);
  - senza nomi molto più fragile sotto T2.1 b = all (TPR 0,02–0,06 su L1 e 0,10–0,18 su L2, cioè
    da metà a due terzi della TPR pulita persi) e T2.4 p = 0,5 (0,04–0,07 su L1, 0,15–0,24 su L2);
  - `message_accuracy` sotto attacco molto più alta a m piccolo: con i nomi 0,08–0,75 su L1,
    0,35–0,92 su L2 e 0,21–0,93 su L3 a m = 4, contro al più 0,002, 0,06 e 0,14 a m = 24;
  - ΔPass@1 come in P6: grande solo sotto T2.4 (29–62 punti), piccolo altrove (≤ 0,42 punti su L2
    DeepSeek sotto T1.4) e su L3 DeepSeek fino a 0,92 punti (da verificare nel report, verifica b).
- **Fase 5 (report): PASSATA (15 dicembre 2026, `docs/milestone_logs/P8_report.txt`; HEAD 8aef609).** `scripts/report_p8.py`
  legge solo lo store e scrive in `$WMB/p8_message_length/report/` (si ferma se la cartella c'è):
  tabelle CSV e LaTeX (pulite e per attacco, m × configurazione × livello × modello e media dei
  modelli), figure PDF e PNG (a: TPR e `message_accuracy` contro m; b: attacchi; c: siti
  sufficienti; d: quote OK/PARTIAL/FAILED), analisi dei siti sufficienti (N_struct ≥ B, programmi e
  funzioni, ricalcolata con la copia `multimark_p8`), verifiche a–d nel log
  (`docs/milestone_logs/P8_report.txt`) e README con le note fisse. ΔTPR = pulita − attaccata
  (ADR-020 §9). Test su dati sintetici in `tests/unit/test_report_p8.py`.
  Esito: 77 file in `$WMB/p8_message_length/report/`, 18 test passati, valori ricalcolati uguali
  a `metrics` in tutte le 1056 righe per modello, nessun artefatto mancante, stato invariato prima e
  dopo. Verifiche: (a) i FAILED dei negativi sono quasi tutti `no_sites` (gli altri solo
  `syntax_error`, uguali in ogni configurazione); (b) su L3 DeepSeek il Pass@1 cambia per
  ClassEval_35 (limite di 5 s, deviazione di P6) e ClassEval_22 (solo in meglio), più tre casi
  isolati di un campione (ClassEval_24, 11, 9); (c) FPR di test sopra l'1% in 74 righe su 144 (67 di
  P8, 7 di P6), fino al 3,1% su L2; (d) a m = 24 con i nomi valori di P6, identità ricontrollata.
  Siti sufficienti: i soli siti strutturali bastano a B in pochi programmi (L1 7–8% a m = 4, 0 da
  m = 12; L3 39% a m = 4) e quasi in nessuno a m = 24.
- **P8 chiuso dal lato degli esperimenti (15 dicembre 2026).** Conclusioni in ADR-020 («Chiusura
  di P8»): siti sufficienti rari senza nomi; versione senza nomi immune a T1.4 e T4.1 e più fragile
  sotto T2.1 e T2.4; `message_accuracy` molto più alta a m piccolo anche sotto attacco; ΔTPR del
  report = pulita − attaccata. Voce completa delle deviazioni in `docs/deviations.md` (P8).
