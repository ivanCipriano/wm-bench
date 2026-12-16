# Rules for integrating a watermarking method

- **Status:** accepted. Decisions of the author of 6 October 2026, with the fourth discrepancy
  case added on 21 October 2026.
- **Scope:** every method of the benchmark (SWEET, ACW, STONE, PromptMark, MCGMark) and every
  method added later.

These rules decide, without a new discussion each time, what to do when a method's paper and its
code disagree, and on which languages a method is run. The audit of each method
(`docs/audit/<method>.md`) states which case was applied; every restriction or change is recorded
in `docs/deviations.md`. A case that fits none of the rules is decided separately and recorded in
the same way.

## 1. Discrepancies between paper and code

1. **The code is consistent with itself but differs from the paper.** The code is followed, the
   difference is documented and, when it is cheap, the paper's variant is also computed as a
   secondary measure (example: the z-score of STONE).
2. **The code is not consistent with itself** (embedding and detection do not agree). The paper is
   followed with a minimal patch, the deviation is recorded and its effect is measured (example:
   γ of MCGMark).
3. **Values tied to the authors' model.** They are adapted to the generators of the benchmark as a
   recorded adaptation (example: the vocabulary of STONE).
4. **A component described in the paper is missing or incomplete in the code.** It is implemented
   from the paper with a minimal patch, behind an option, **only if the paper specifies it
   completely** (algorithm and parameters). If it needs data or choices that the authors did not
   specify, the component is not rebuilt and the case is treated as a limitation. Added on
   21 October 2026; first case: the outliers of MCGMark, patch 0004 (D32).

## 2. Languages

A method is run on the languages that its paper declares **and** that its code actually handles.
If either condition is missing, that language is `NOT_APPLICABLE`: no porting, no new rules or
parsers.

Exception: a method that does not depend on the language in any way (it uses only the tokenizer
and the logits, like SWEET) is run on all four languages, and this is reported as an extension
(D19).

Every restriction is recorded in `docs/deviations.md` and justified in the method's audit. A
doubtful case (for example, a language that the paper does not name but that the code seems to
handle) is decided separately.
