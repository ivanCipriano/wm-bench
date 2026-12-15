# ADR-020 — P8: lunghezza del messaggio dei post-hoc (`multimark_m4` … `multimark_m24`)

**Stato:** accettato (piano P8 approvato dall'utente il 10 dicembre 2026, scelte (a)–(g) e
aggiunte 1–5); **P8 chiuso dal lato degli esperimenti il 15 dicembre 2026** (fasi 0–5 passate,
esito e conclusioni in fondo a «Verifiche»). **Contesto:** ADR-002 (copie patchate), ADR-013 (congelamento), ADR-017 (metriche
multi-bit), ADR-019 (congelamento dei post-hoc e controllo sul test).

## Problema

P6 misura `multimark` solo a m = 24 bit di messaggio (B = m + 4t = 32 posizioni, t = 2). P8 misura
come cambiano rilevazione, capacità e siti sufficienti al variare di m ∈ {4, 8, 12, 16, 20, 24}, con
un numero di bit di controllo p proporzionato (2, 4, 6, poi 8). A b2b6c18 la libreria fissa
p = 4t; il parametro libero (`Config.parity_bits`) e la matrice `maxdist` sono arrivati dopo il
congelamento di P6 (commit 1f5e835 … 3ffc8ff). Vincoli: il submodule resta a b2b6c18, i file
congelati di P6 e gli hash delle configurazioni esistenti non cambiano, la guardia di P6 non si
indebolisce, `configs/config.yaml` è condiviso con Simone.

## Decisione

1. **Un metodo per lunghezza** (strada (A) del piano): `multimark_m4`, `_m8`, `_m12`, `_m16`,
   `_m20`, `_m24` (`P8_METHODS` in `bench.domain.enums`, adapter in
   `src/bench/methods/adapters/multimark_p8.py`). Ognuno è una sottoclasse di `MultimarkAdapter`
   con `message_bits = m` fisso: metriche (`MetricsStage._message_bits`), report e negativi
   (`DetectStage._input` → `adapter.message_for`) leggono la lunghezza dal metodo senza modifiche.

   | Metodo | m | `parity_bits` (nativo) | `code.matrix` | B |
   |---|---|---|---|---|
   | `multimark_m4` | 4 | 2 | `maxdist` | 6 |
   | `multimark_m8` | 8 | 4 | `maxdist` | 12 |
   | `multimark_m12` | 12 | 6 | `dmin4` | 18 |
   | `multimark_m16` | 16 | omesso (4t = 8) | `dmin4` | 24 |
   | `multimark_m20` | 20 | omesso (4t = 8) | `dmin4` | 28 |
   | `multimark_m24` | 24 | omesso (4t = 8) | `dmin4` | 32 |

   `t = 2` e il proponente statico restano fissati; la matrice è fissata per metodo (rifiutata se
   diversa); `parity_bits` non è un iperparametro della griglia ma una costante della classe, e si
   omette per p = 8 (scelta (c)), così a m = 16, 20, 24 la libreria percorre lo stesso codice di P6.
2. **Semi identici a P6.** Chiave `derive_seed(global_seed, "wm-key", "multimark", key_id)`
   (non il nome del metodo); messaggio atteso = ultime m cifre del messaggio a 24 bit di
   `multimark`, cioè `v % 2**m` con lo stesso `v`; esche con l'etichetta `multimark` (lo shim di
   P8, `shims/bench_shims/multimark/shim_p8.py`, passa `method="multimark"` alla rilevazione).
3. **Copia separata della libreria** `build/patched/multimark_p8` = submodule b2b6c18 + le 15 patch
   di `patches/multimark_p8/` (`format-patch b2b6c18..3ffc8ff`, copiate senza modifiche; scelta
   (a)). `apply_patches.sh multimark_p8` (o un nome `multimark_m*`) la rifà senza toccare
   `build/patched/multimark`; senza argomenti lo script fa le copie di prima.
   `scripts/p8_copy_check.py tree` la confronta con `tree_3ffc8ff.txt` (blob git, file mancanti o
   in più). `multimark_p8.source_commit` = b2b6c18, quindi il `config_hash` ha lo stesso commit di
   P6; le patch non entrano nello hash (come per tutte le copie).
4. **Configurazioni:** quattro etichette per metodo, `B_names` (`names.bits_per_name: 2`),
   `B_nonames` (`names.variant: V0`), `D_names` (le opzioni di 3fed1f1c1e24) e `D_nonames`
   (`V0` + `binding_order`), nelle griglie `configs/hpo/multimark_mX.yaml` con l'hash in commento.
   La campagna ne usa 22: le quattro per m = 4 … 20 e solo `B_nonames`, `D_nonames` per m = 24
   (`P8_CAMPAIGN_LABELS`). A m = 24, `B_names` e `D_names` hanno **gli stessi hash di P6**
   (e52b040770df, 3fed1f1c1e24) sotto un altro nome di metodo, quindi in celle diverse dello store
   (i percorsi contengono il metodo); servono al controllo di fase 1. `B_nonames` a m = 24 ha
   l'hash dell'ablazione V0 di P4 (ebeb5a0753cd). Gli altri 20 hash sono nuovi e distinti.
5. **Controllo a 24 bit** (fase 1, scelta (g)): `multimark_m24` `B_names` e `D_names` su tutto L1
   test, poi `scripts/p8_check_m24.py`: codice marcato, stato, `expected_message`, rilevazione dei
   positivi (per `parent_id`) e di `neg_human` (per `sample_id`, tutto `extra` compreso) e decisioni
   con la soglia di P6 devono coincidere con `multimark`. Se non coincidono P8 si ferma.
6. **Soglie e congelamento.** Soglie L1+L2 su sviluppo all'1% di FPR, mai sul test. Il ramo di P8
   di `FreezeStage` (`_run_p8`, solo per `P8_METHODS`) scrive `freeze/<metodo>.json` con una cella
   con etichetta per configurazione della campagna, soglia definitiva e non `underpowered` con il
   suo sha256, commit e patch della copia (deve essere b2b6c18 + le patch attuali di
   `patches/multimark_p8`), sha256 dei file del metodo (metodo, griglia, attacchi); lo lancia
   `scripts/p8_freeze.py` dal nodo di login (scelta (d)). Così `metrics` sul test
   (`_check_test`) controlla che ogni hash sia congelato, senza `allow_provisional_test` e senza
   toccare `posthoc_freeze.py`. Il registro di P6 non cambia.
7. **Pianificazione sul test con `hpo.grid=multimark_mX`** (scelta (e)): i metodi di P8 non sono
   nel registro, quindi la guardia di P6 (`plan_cells`) non li riguarda e la griglia espande le
   celle di test nelle sue configurazioni. È la falla documentata di `CellPlanner._selected`
   (ADR-019): qui è lecita perché sul test non si sceglie nulla (le configurazioni sono fissate
   prima, le soglie vengono da sviluppo e `metrics` rifiuta gli hash non congelati), ma è una
   deviazione dichiarata (`docs/deviations.md`, voce P8). La campagna limita i punti con
   `hpo.points` (a m = 24 esclude le due configurazioni del controllo).
   **Correzione dell'11 dicembre 2026 (prima del test).** La griglia espandeva sul test watermark,
   execute e detect, ma non `metrics`: `MetricsStage.sweep_cell` restituiva `split != "test"`
   (ADR-017 §5), quindi le celle di test di metrics restavano senza hash (4 per L1+L2 e 2 per L3
   invece di 16 e 8), con il default del metodo, che non è congelato, e `_check_test` le avrebbe
   rifiutate. Lo ha fermato il blocco 1 della fase 3 nei controlli, prima di inviare. Ora
   `sweep_cell` è `split != "test" or method in P8_METHODS`: per i soli metodi di P8 metrics ha una
   cella di test per configurazione, come le altre fasi; per tutti gli altri metodi (P6 compreso)
   nulla cambia. Verificato prima della correzione: nessun controllo sul test confronta il commit del
   repository (`repo_commit`, `repo_dirty`) del record di congelamento con l'HEAD (stanno solo nel
   manifest, `store/manifest.py:59`, `:199`; li legge solo `scripts/p8_freeze.py` per stamparli);
   `_check_test` (`metrics.py`) prende la cella congelata del `config_hash` della cella
   (`record.cell(model, language, cfg_hash)` quando il record ha più configurazioni) e confronta lo
   sha256 della soglia letta, che `_refs` costruisce con lo stesso hash
   (`threshold_ref(method, model, language, cfg_hash, levels)`); i file del metodo nel record
   (`files_sha256`) non comprendono `metrics.py`.
   **Estensione del 12 dicembre 2026 (prima degli attacchi, fase 4).** Lo stesso difetto valeva
   sotto attacco: con `hpo.grid` le celle di test con attacco di attack, execute
   (`source=attacked`) e detect restavano senza hash (4 invece di 16 per punto su L1+L2 in
   `multimark_m4`), cioè con il default non congelato, mentre metrics si espandeva già.
   `AttackStage.sweep_cell`, `ExecuteStage.sweep_cell` (solo `attacked`) e
   `DetectStage.sweep_cell` valgono ora anche sul test per i soli `P8_METHODS`; per gli altri
   metodi nulla cambia (P6 compreso: la griglia sul test resta rifiutata). Uscite separate per
   configurazione: i percorsi di `attacked_ref` (`attack.py`), `execution_ref` (`execute.py`, file
   parziale della ripresa accanto all'uscita), `detection_ref` e cartella di ripresa del worker
   (`detect.py`, `_runs/detect/<metodo>/<modello>/<cfg>/attacked/<attacco>/<punto>/…`) e
   `metrics_ref` contengono il `config_hash`; gli `item_id` della ripresa sono i `sample_id` dei
   campioni attaccati, che contengono metodo e `config_hash` del genitore. A m = 24 `hpo.points`
   esclude B_names e D_names: le celle della fase 1 non vengono ripianificate.
8. **Attacchi** (scelta (b)): su L1 e L2 gli otto punti di P6 (T1.4 natural r = 1,0, T1.4 random
   r = 0,5, T1.5 k = 5, T1.6 convert, T2.1 b = all, T2.4 p = 0,5, T2.5 n = 2 around, T4.1
   rename = true); su L3 solo T1.4 natural, T1.6 convert e T2.5 n = 2 around. Nessun yaml nuovo in
   `configs/attack/`. Il seme degli attacchi casuali è per campione,
   `derive_seed(global_seed, "attack", attacco, punto, sample_id del marcato)` (`sample_rng`), e il
   `sample_id` del marcato contiene nome del metodo e `config_hash`: lunghezze e configurazioni
   diverse ricevono estrazioni diverse sullo stesso programma, e `multimark_m24` non rifà gli
   attacchi di P6 nemmeno con lo stesso hash (per questo a m = 24 con i nomi valgono le celle di
   P6).
9. **Report** (`scripts/report_p8.py`, fase 5, solo lettura dello store): `nreg_k` solo se
   2^m ≥ 16·k (`nreg16` per m ≥ 8, `nreg1024` per m ∈ {16, 20, 24}), altrimenti «n/d»; nelle
   didascalie sempre il livello del caso, `message_accuracy` = 2^−m e `bit_accuracy` = 0,5
   (aggiunta 5). A m = 24 con i nomi si leggono le metriche di P6. TPR, `message_accuracy` e
   `bit_accuracy` si ricalcolano dalle rilevazioni e devono coincidere con `metrics` (altrimenti il
   report esce con errore); IC come in P6 (bootstrap per problema per TPR e `message_accuracy`, appaiato
   per ΔTPR, Wilson per le quote, Clopper-Pearson per l'FPR); la media dei due modelli usa gli
   stessi ricampionamenti dei problemi. ΔTPR = TPR pulita − TPR attaccata sugli stessi programmi
   (positivo = perdita, come ΔPass@1; la tabella di controllo della fase 4 usava il segno opposto).
   I siti sufficienti (N_struct ≥ B = m + p) si ricalcolano con la copia `multimark_p8` sul codice
   non marcato dei positivi, perché il numero di siti dell'inserimento non è nello store.

## Codice comune toccato (solo aggiunte compatibili)

- `src/bench/domain/enums.py`: `P8_METHODS`, unito a `KNOWN_METHODS`.
- `configs/config.yaml`: sei voci in `methods_catalog`; `methods` di default invariato.
- `configs/resources/default.yaml`: i metodi di P8 su CPU (`gpu_methods_by_stage`), come i post-hoc.
- `scripts/apply_patches.sh`: copia `multimark_p8` e nomi `multimark_m*`.
- `src/bench/pipeline/stages/freeze.py`: ramo `_run_p8` e `p8_copy_problems`, usati solo se il
  metodo è in `P8_METHODS` (il piano prevedeva il solo script; il ramo nella fase dà al record lo
  stesso manifest e la stessa provenienza degli altri congelamenti).
- `src/bench/doctor.py` (`PatchedCopiesCheck`): i metodi di P8 sono nel catalogo, quindi il doctor
  controlla anche la copia `multimark_p8`. Il controllo non è bloccante per chi non usa P8: se la
  copia manca o è vecchia, i sei metodi danno **WARN** quando nessuno di loro è fra i `methods`
  richiesti, e **FAIL** solo quando lo è (per esempio `methods=[multimark_m4]`). Righe ed exit code
  degli altri metodi restano quelli di b0ecb03 (Simone compreso, che non deve costruire la copia).

Invariati: `multimark.py`, `posthoc_freeze.py`, `calibrate.py`,
`report.py`, `chains.py`, `base.py`, la copia `build/patched/multimark`, `patches/multimark/`,
`configs/method/multimark.yaml`, `configs/hpo/multimark.yaml`, `configs/freeze/*`, `freeze/*.json`,
`configs/attack/*.yaml`. `metrics.py` è cambiato l'11 dicembre 2026 solo in
`MetricsStage.sweep_cell` (correzione del punto 7); `attack.py`, `execute.py` e `detect.py` il
12 dicembre 2026 solo nei loro `sweep_cell` (estensione del punto 7).

## Verifiche

- `tests/unit/test_p8_adapters.py`: profili, nativi, valori fissati e rifiuti, i 24 hash (22 della
  campagna + 2 del controllo) con la libreria b2b6c18, identità con P6 e P4 a m = 24, commenti delle
  griglie, semi, coerenza di `message_bits` fra inserimento, negativi e metriche, esche dello
  shim; con la copia `multimark_p8` presente, un giro di inserimento e rilevazione per lunghezza
  (`codeword_length` = m + p, tutti i bit) e l'identità con P6 a 24 bit.
- `tests/unit/test_p8_freeze.py`: record di P8, rifiuti (soglia provvisoria, commit, patch), soglie
  mancanti, `_check_test` con il record, celle di test di P8 fuori dalla guardia di P6, file della
  guardia di P6 invariati; celle di test di `metrics` per configurazione (16 L1+L2 e 8 L3 per
  `multimark_m4`, 8 e 4 per `multimark_m24` con `hpo.points`), uguali a quelle di watermark e
  detect, con soglia e uscita della propria configurazione; celle di test di `metrics` di acw,
  stone, mcgmark e sweet invariate con la griglia; `multimark` e `mcss` con la griglia sul test
  ancora rifiutati.
- `tests/unit/test_p8_attack_cells.py`: sotto attacco attack, execute, detect e metrics hanno le
  stesse celle, una per configurazione (m4, m12; m24 con `hpo.points`), punto, modello e livello
  (8 punti su L1+L2, 3 su L3, `attack_points` con più attacchi filtrato per attacco), mai senza
  hash; uscite con il `config_hash` e tutte distinte; ingresso di attack = codice marcato della
  propria configurazione; `sample_id` diversi fra configurazioni; a m = 24 nessuna cella B_names
  o D_names; acw, stone, mcgmark, sweet invariati; `multimark` e `mcss` ancora rifiutati.
- `tests/unit/test_apply_patches_p8.py`, `tests/unit/test_p8_scripts.py`, `tests/unit/test_config.py`.
- `tests/unit/test_doctor.py::test_p8_copy_is_optional_unless_requested`: copia `multimark_p8`
  assente o vecchia → WARN sui metodi di P8 non richiesti, righe degli altri metodi identiche a
  quelle del catalogo senza P8 ed exit code 0; FAIL solo per il metodo di P8 richiesto.
- `test_posthoc_config_hashes.py`, `test_posthoc_freeze.py`, `test_posthoc_adapters.py`
  invariati e verdi.
- `scripts/p8_plan_snapshot.py` (aggiunta 1): celle pianificate e hash dei metodi esistenti,
  per fase, con il codice di prima e di dopo (in locale: 10 insiemi su 10 identici).
- Fase 0 sul cluster: copia uguale a `tree_3ffc8ff.txt`, test della libreria dalla copia P8
  nell'ambiente `posthoc` (Python 3.11; demo riportata a parte), suite unitaria, snapshot,
  prova a vuoto.
- Golden della libreria (`tests/test_golden_embed_detect.py` della copia P8): il confronto byte per
  byte vale nell'ambiente in cui il JSON è stato prodotto (PC, Python 3.13); sul cluster si
  confronta con tolleranza sui float, `math.isclose(rel_tol=1e-12, abs_tol=0)`, e tutto il resto
  (struttura, chiavi, tipi, codici, stati, siti, messaggi, decisioni) identico (fase 0 v2,
  decisione dell'utente del 10 dicembre 2026). La prova di identità con P6 nello stesso ambiente è
  il controllo a 24 bit della fase 1 (`p8_check_m24.py`).
- Esito della fase 0 (10 dicembre 2026, `docs/milestone_logs/P8_phase0_v3.txt`): la v1 si è fermata
  sul golden confrontato byte per byte (un solo float diverso nell'ultima cifra, differenza relativa
  1,4e-15); la v2, con la tolleranza, è stata interrotta a mano prima dei test; la v3, identica alla
  v2, è passata. Copia P8 uguale a `tree_3ffc8ff.txt` (86 file); `parity_bits` 27 passati; golden
  MATCH (268 float, 1 diverso entro la tolleranza: lo score di
  `mcss|codenet/p02911/python/s079035776`, 1,365e-15; nessuna differenza non float); altri test della
  libreria 833 passati e 1 saltato; demo a parte (2 falliti per `ruff` assente in `posthoc`,
  1 saltato); ruff e mypy puliti; test di P8 31 passati senza salti; `tests/unit` 1111 passati e
  1 saltato (eslint noto a parte); celle pianificate identiche prima e dopo in 10 insiemi su 10
  (comprese le 9 fasi in errore di `method=mcss` e `method=multimark`, uguali prima e dopo);
  prove a vuoto 4 celle (fase 1) e 88 (sviluppo); guardia di P6 e copia di P6 invariate.
- Esito della fase 1 (10 dicembre 2026, `docs/milestone_logs/P8_phase1_check_m24.txt`):
  `multimark_m24` B_names e D_names su tutto L1 test Python, entrambi i modelli, IDENTICAL a
  `multimark` di P6 su codice marcato (2676 campioni per cella, sha256 del codice uguale), stato,
  `expected_message`, rilevazione dei positivi (2676) e di `neg_human` (928) con tutto `extra`, e
  decisioni con la soglia di P6; nessun campione mancante; 4 job COMPLETED con exit 0:0; copie di P6
  e di P8 invariate. La copia `multimark_p8` rifà P6 esattamente: il punto 5 è soddisfatto.
- Esito della fase 2 (10 dicembre 2026, `docs/milestone_logs/P8_phase2a_check.txt` e
  `P8_phase2b_freeze.txt`): 88 + 88 celle di sviluppo L1+L2 complete, 18 job COMPLETED con exit
  0:0; 44 soglie L1+L2 all'1% di FPR senza segnalazioni (FPR di sviluppo 0,40–1,00% su 2000
  negativi); circa il 42% dei negativi di sviluppo fallisce (punteggio minimo) nelle configurazioni
  senza nomi, il 21% con B_names e il 4% con D_names; l'FPR per parte supera l'1% in 59 casi su 132,
  fino al 4,8% sui nativi di L2 (250 negativi). Sei record `freeze/multimark_m*.json` con 22 hash e
  44 celle; record di P6 e copia di P6 invariati (punto 6).
- Esito della fase 3 (12 dicembre 2026, `docs/milestone_logs/P8_phase3_m*.txt` e
  `P8_phase3_check.txt`, HEAD 9dfbc12): test senza attacco L1, L2 e L3 (ClassEval), 48 job
  COMPLETED con exit 0:0, 132 righe di P8 (22 configurazioni × 3 livelli × 2 modelli) più le 12 di
  P6 (m = 24 con i nomi); foto della pianificazione dei metodi esistenti identica alla fase 0;
  copie e record di congelamento invariati. In sintesi: la TPR non dipende da m (stessa
  configurazione, livello e modello) salvo le differenze dovute alle soglie; `message_accuracy`,
  `bit_accuracy` e la quota OK crescono al calare di m; senza nomi la TPR è molto più bassa
  (L1 0,10–0,16 contro 0,29–0,63 con i nomi) e il 38–42% dei campioni di L1 è FAILED; l'FPR sui
  negativi umani del test supera l'1% in 65 righe su 132, fino al 3,1% su L2 (m16 D_nonames
  Qwen); ΔPass@1 è zero ovunque tranne su L3 DeepSeek (da −0,18 a +0,73 punti), da verificare.
- Esito della fase 4 (15 dicembre 2026, `docs/milestone_logs/P8_phase4_m*.txt` e
  `P8_phase4_check.txt`, HEAD 23c346d): test con attacco, otto punti su L1 e L2 e tre su L3, 58 job
  COMPLETED con exit 0:0, 836 righe di P8 (22 configurazioni × 19 punti × 2 modelli) più le 76 di
  P6 (m = 24 con i nomi), tutte presenti; copie, record di congelamento e immagine di L3 invariati.
  In sintesi: senza nomi ΔTPR = 0 sotto T1.4 (natural e random) e quasi zero sotto T4.1 (≤ 0,03),
  perché senza nomi il messaggio non sta sui nomi; sotto T1.4 natural la versione senza nomi supera
  quella con i nomi su L1 (TPR 0,10–0,16 contro 0,04–0,09) e su L3 (0,46–0,55 contro 0,15–0,37) ma
  non su L2 (0,26–0,42 contro 0,36–0,64); senza nomi molto più fragile sotto T2.1 b = all (TPR
  0,02–0,06 su L1, 0,10–0,18 su L2) e T2.4 p = 0,5 (0,04–0,07 su L1, 0,15–0,24 su L2);
  `message_accuracy` sotto attacco molto più alta a m piccolo (con i nomi, a m = 4: 0,08–0,75 su L1,
  0,35–0,92 su L2, 0,21–0,93 su L3; a m = 24 al più 0,002, 0,06 e 0,14); ΔPass@1 grande solo sotto
  T2.4 (29–62 punti, come in P6), altrove al più 0,42 punti su L1 e L2 e 0,92 su L3 DeepSeek.
- Esito della fase 5 (15 dicembre 2026, `docs/milestone_logs/P8_report.txt`, HEAD 8aef609): report
  in `$WMB/p8_message_length/report` (77 file: tabelle CSV e LaTeX, figure a–d, siti sufficienti,
  verifiche, README), 18 test del report passati, solo lettura dello store. 1056 righe per modello
  (24 configurazioni × 22 tabelle × 2 modelli) e 528 medie; TPR, `message_accuracy` e
  `bit_accuracy` ricalcolate dalle rilevazioni uguali a `metrics` in tutte le righe; ogni campione
  attaccato appaiato al suo genitore; nessun artefatto mancante, nessun problema; copie, record di
  congelamento, immagine di L3 e file tracciati invariati prima e dopo. Verifiche:
  - (a) le rilevazioni FAILED dei negativi sono quasi tutte `no_sites`; le altre sono solo
    `syntax_error`, le stesse per ogni configurazione (16 su L1 dev, 30 nell'integrazione, 450 su
    L3 test). Senza nomi i FAILED sono il 55–56% dei negativi umani di L1 dev, il 34–36% di L1 test,
    il 17–21% di L2 test e il 40% di L3 test (con i nomi: B 14–32%, D 0–6,5%). Sui positivi di L1
    test l'inserimento FAILED è il 40,2% (B_nonames), 38,8% (D_nonames), 28,2% (B_names) e 0,3%
    (D_names), sempre per assenza di siti nel codice non marcato (3 errori di sintassi);
  - (b) Pass@1 di L3 diverso dalla baseline: con DeepSeek 134 coppie (cella, problema) in 94 celle,
    cioè ClassEval_35 in tutte le 94 (255 campioni rotti: limite di 5 s per classe di test, deviazione
    di P6; tempi 4,3–5,0 s nella baseline, 5,1 s nei marcati e negli attaccati), ClassEval_22 in 39
    celle solo in meglio (56 campioni che falliscono nella baseline passano; classe già segnalata in
    P7.b) e ClassEval_24 in una cella (un campione); con Qwen 4 coppie in 2 celle con attacco
    (ClassEval_24, ClassEval_11 e ClassEval_9, un campione ciascuno), casi isolati fuori dai casi
    noti; dettaglio in `checks/pass1_L3_changes.csv`;
  - (c) FPR sui negativi umani del test sopra l'1% in 74 righe pulite su 144 (per modello): 67 su
    132 di P8 (31 su L2, 19 su L1, 17 su L3; 41 senza nomi, 26 con i nomi) e 7 su 12 di P6. Il
    controllo della fase 3 ne contava 65 perché leggeva i valori arrotondati a tre decimali (due
    righe di L3 all'1,01% e all'1,04%). Massimi: 3,1% su L2 (31/1000, Clopper-Pearson [2,1; 4,4],
    m16 D_nonames Qwen), 2,4% su L1 (22/928), 1,5% su L3 (330/22.267). Le soglie sono calibrate
    all'1% sui negativi di sviluppo L1+L2 insieme e non si ricalibrano sul test; lo stesso accade in
    P6 (per esempio D_names su L2 con Qwen 1,7%);
  - (d) a m = 24 con i nomi le righe vengono da `multimark` e52b040770df e 3fed1f1c1e24 (P6) e i
    valori ricalcolati coincidono con le metriche di P6; su L1 test stato, punteggio e decisione
    identici fra P6 e `multimark_m24` della fase 1 (2676 campioni per cella, entrambi i modelli).
- I negativi umani di L3 sul test (22.267 per modello) sono le 94 classi canoniche di ClassEval più
  le 22.173 funzioni Python dello split di test di CodeSearchNet (`data/negatives/L3_python_native.parquet`,
  ADR-016; `DetectStage` usa per L3 i soli nativi del livello filtrati per split): è lo stesso
  insieme dell'FPR di L3 di P6 (n = 22.267 in `P6_metrics_test_*_L3.txt`; l'FPR della sola
  ClassEval è `fpr_human|classeval`).
- **Chiusura di P8: conclusioni principali** (valori del report; TPR all'1% di FPR, media dei
  modelli dove non detto):
  - **siti sufficienti:** i siti strutturali da soli bastano a B = m + p posizioni in pochi
    programmi, e quasi in nessuno al messaggio intero. Programmi con N_struct ≥ B: su L1 7–8% a
    m = 4, 1% a m = 8, 0 da m = 12; su L2 21–24%, 4%, poi al più 1%; su L3 39%, 12%, 5%, poi al più
    3%. Con i nomi (N_struct + nomi ≥ B, B e D): su L1 24% e 49% a m = 4, al più 0,1% a m = 24; su
    L2 57% e 84% contro 2% e 7%; su L3 73% e 96% contro 7% e 20%. Per funzione la quota è ancora più
    bassa su L3 (classi con molti metodi brevi: 4% senza nomi a m = 4). I conteggi dei siti nelle
    rilevazioni coincidono con quelli ricalcolati con la libreria in tutte le celle senza nomi.
    I nomi portano la maggior parte della capacità, e accorciare il messaggio è l'unico modo per
    stare nei siti strutturali;
  - **senza nomi immune a T1.4 e T4.1:** ΔTPR = 0 sotto T1.4 (natural e random) e al più 0,03
    sotto T4.1, perché il messaggio non sta sui nomi; sotto T1.4 natural supera la versione con i
    nomi su L1 e L3, non su L2;
  - **senza nomi più fragile sotto T2.1 e T2.4:** con i soli siti strutturali T2.1 b = all toglie
    da metà a due terzi della TPR pulita (resta 0,02–0,06 su L1 e 0,10–0,18 su L2) e T2.4 p = 0,5 la
    porta a 0,04–0,07 su L1 e 0,15–0,24 su L2;
  - **`message_accuracy` molto più alta a m piccolo, anche sotto attacco** (con i nomi, a m = 4 fino
    a 0,75 su L1, 0,92 su L2 e 0,93 su L3 sotto attacco, contro al più 0,14 a m = 24), mentre la
    TPR non dipende da m a parità di configurazione (salvo le soglie);
  - **convenzioni del report:** ΔTPR = TPR pulita − TPR attaccata sugli stessi programmi (positivo =
    perdita, come ΔPass@1; la tabella di controllo della fase 4 usava il segno opposto);
    `bit_accuracy` conta 0 bit per le rilevazioni fallite; livello del caso in ogni figura e
    didascalia; a m = 24 con i nomi valgono i risultati di P6;
  - **limiti:** FPR di test sopra l'1% in circa metà delle celle, come in P6 (verifica c); libreria
    modificata dopo il congelamento solo per P8 (`parity_bits`, `maxdist`); sotto T1.4, T1.5, T2.1 e
    T2.5 lunghezze e configurazioni diverse ricevono estrazioni diverse dell'attacco.

## Conseguenze

- Per il benchmark dei cinque metodi e per P6 nulla cambia: stesse celle, stessi hash, stessi file
  congelati; P8 scrive solo celle nuove sotto nomi di metodo nuovi (`*/multimark_m*/…`).
- I risultati di P8 a m = 24 senza nomi e a m < 24 vengono da una libreria modificata dopo il
  congelamento di P6: è dichiarato come deviazione e vale solo per P8. Il controllo a 24 bit dice
  se la libreria nuova rifà P6.
- Gli stessi `config_hash` sotto due nomi di metodo (m = 24 con i nomi) sono voluti; chi aggrega per
  hash deve aggregare anche per metodo.
