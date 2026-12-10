# Patch della copia di P8 (`build/patched/multimark_p8`)

Copia della libreria usata **solo** dai metodi di P8 (`multimark_m4` … `multimark_m24`, ADR-020).
`mcss` e `multimark` (P6) continuano a usare `build/patched/multimark`, cioè il submodule a
b2b6c18 senza patch (`patches/multimark/README.md`), che non cambia.

- **Base:** il submodule `third_party/multimark` a b2b6c18 (non si sposta: il commit è congelato
  da P6, `configs/freeze/posthoc.yaml`).
- **Patch:** le 15 patch qui, generate dall'utente nel repository della libreria con
  `git format-patch --binary b2b6c18..3ffc8ff` e copiate senza modifiche (decisione dell'utente
  del 10 dicembre 2026, punto (a) del piano P8). Applicate a b2b6c18 danno l'albero di 3ffc8ff.
- **Elenco di riferimento:** `tree_3ffc8ff.txt` = `git ls-tree -r 3ffc8ff` (86 file). Non è una
  patch: `apply_patches.sh` prende solo i file `NNNN-*.patch`.

```bash
bash scripts/apply_patches.sh multimark_p8      # anche: multimark_m4 ... multimark_m24
python scripts/p8_copy_check.py tree build/patched/multimark_p8 patches/multimark_p8/tree_3ffc8ff.txt
```

`build/patched/multimark_p8.source_commit` vale b2b6c18 (commit del submodule: entra nel
`config_hash` come per P6, le patch no) e `build/patched/multimark_p8.patches.sha256` elenca gli
sha256 delle 15 patch (lo controllano il congelamento di P8 e `bench doctor`). Senza argomenti
`apply_patches.sh` non rifà questa copia.

| Patch | Commit | Contenuto | Codice di `multimark/` |
|---|---|---|---|
| 0001 | ecbece2 | P3, PIPELINE v1.3.14 | no |
| 0002–0005 | 481d1cd, 6f61bd5, af5c1f3, 6f58fdc | PIPELINE v1.3.15–v1.3.18 | no |
| 0006–0008, 0010 | 19eef36, 756c2ba, a5af15d, 8ca6db5 | P7, dimostratore (`multimark/cli`, Streamlit) | solo `multimark/cli` |
| 0009 | a929138 | PIPELINE v1.3.19 | no |
| 0011 | 1f5e835 | P8, test con i valori di riferimento prima di `parity_bits` | no (test) |
| **0012** | 6e63779 | **P8, `Config.parity_bits` (numero di bit di controllo libero) e matrice `maxdist`** | **sì** |
| 0013 | b959850 | P8, report di esempi | no |
| **0014** | 22ab5a4 | **P8, `codec_check.analyse` con B > 9** | **sì** |
| 0015 | 3ffc8ff | P8, documentazione del limite di `analyse` | no |

Con `parity_bits` omesso (`None`) la libreria usa 4t bit di controllo come a b2b6c18: i metodi di
P8 lo omettono per m = 16, 20, 24 e lo passano (2, 4, 6) per m = 4, 8, 12. A 24 bit con i nomi
la copia deve rifare P6 esattamente (controllo di fase 1, `scripts/p8_check_m24.py`).
