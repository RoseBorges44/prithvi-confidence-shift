# Plan of the exploratory analyses, part 3

**Status.** Written on 2026-12-06, after the single run of the frozen analysis script, after the opening of the regime key and after the exploratory analyses E1 to E10 (`plano_exploratorio.md`, `plano_exploratorio_2.md`, `plano_isomax.md`). It is committed before the code below is run on the real margins. Nothing here is confirmatory: no category of section 1 of `preregistro.md` is applied, no p-value is computed, and the results go to a section of the dissertation labeled exploratory.

**What is already known.** The point estimates of the unflagged error rate per regime on the validation set, the source test, the pooled target and each target event are in the tables of the confirmatory run (`regimes.csv`). For R3: 0.111 on validation, 0.150 on the source test, 0.290 on the pooled target, 0.128 on Bolivia. What has not been computed is the uncertainty of the change between the source test and the target. This plan fixes how it is computed and how it is read before it exists.

**Rules.** The rules of `plano_exploratorio.md` apply unchanged:

- Every analysis in this plan is reported, whatever it shows.
- The frozen scripts (`analysis/analise_congelada.py`, `nucleo.py`, `reamostragem.py`, `categorias.py`) are not changed. The new code imports them read-only, checks their SHA-256 against `analysis/README.md` at the start, and lives in `analysis/exploratoria/`.
- The tables of the confirmatory run and of E1 to E10 are not replaced. New outputs go to a separate folder (`resultados/semana13/`).
- MSP, τ (per run, from the validation margins), error and the unflagged error rate P(MSP ≥ τ | error) are computed as in `nucleo.py`. Regime values are the mean over the 5 seeds.
- Any change to this plan after the first computation is added at the end, with its date and reason.

**Inputs.** The margin and label files of the target inference (`run_<code>_s<seed>_<set>.npz`, `labels_<set>.npz`), the regime key and the output of the confirmatory run (`resultados.json`). Sets: validation, source test, Bolivia and the T2 core windows (primary target units). No model is run.

## E11. Change of the unflagged error rate from the source test to the target

Question: by how much does the unflagged error rate at the conformal threshold change from the source test to the target, with what uncertainty, and is the change present in every target event?

- **Comparator.** The source test, not the validation set. τ is fitted on the validation set, so its unflagged error rate is near α by construction and is not a fair reference. The validation value is reported for reference only.
- **Quantities, per regime (R1, R2, R3).** U_src (source test), U_tgt (pooled primary target), U_e (each of the five target events), U_T2 (the four WorldFloods v2 events pooled), U_val (validation). Each is the unflagged error rate pooled over the pixels of the set, per seed, averaged over the 5 seeds.
- **Contrasts.** Difference D = U_tgt − U_src, in percentage points, and ratio U_tgt / U_src. The same for each event (U_e − U_src, U_e / U_src) and for T2 pooled. Also U_T2 − U_Bolivia: Bolivia is the only target event labeled with the protocol of the source, so this contrast separates the four events labeled from Copernicus EMS maps from it. For reference, U_tgt / U_val.
- **Headline.** R3 is the headline regime, as in H1 against H2. R1 and R2 are reported in the same table.
- **Intervals.** The bootstrap of section 6 of `preregistro.md`, with the draws of the confirmatory run reproduced exactly: `numpy.random.default_rng(0)`, seed draws of R1 and R3, then the source test units within source events, then the target units within target events, then the seed draw of R2, with B equal to that of the confirmatory run (10,000). In each replicate the unflagged error rate is computed from per-unit counts with τ of each run fixed, as in the frozen script. The ratio is the ratio of the replicate rates. Percentile intervals of 90% and 95% (numpy linear rule). The validation set is not resampled; in U_tgt / U_val only its seeds are.
- **Check that the draws are the same.** Before anything is written, the script recomputes from the same draws the intervals of Δ_shift (AUROC_e, target minus source test) of each regime, pooled and per event, and stops unless they equal those of `resultados.json` within 1e-9. It also stops unless τ of every run and the point values of the unflagged error rate per regime and set equal those of the confirmatory run within 1e-9.
- **Sensitivity.** The pooled contrasts again with the two-stage bootstrap of the confirmatory run (events resampled, then units within events; scenario `reamostra_eventos`), checked in the same way against its Δ_shift intervals. Per-event contrasts are not computed under this scheme, because an event that is not drawn has no value in that replicate.

## Reading, fixed before the intervals exist

These are rules for the wording of the dissertation, not decision categories.

1. The number in the summary sentence of the dissertation is the R3 ratio U_tgt / U_src with its 90% interval from the primary scheme. If the two-stage interval of the same ratio contains 1 and the primary does not, both intervals are reported wherever the number appears.
2. If the 90% interval of the pooled R3 ratio contains 1, no sentence says that the threshold left more errors unflagged on the target than on the source test. The text then uses only what does not depend on the pooled change: coverage and the unflagged error rate vary from event to event.
3. If the 90% interval of the Bolivia contrast (U_Bolivia − U_src, R3) contains 0 or lies below it, any sentence about the pooled change says that it comes from the four WorldFloods v2 events and is not seen in Bolivia, and names the label protocol as one of the explanations that this design cannot separate from geography.
4. No sentence compares the target with the validation set without saying that τ was fitted on it.

## Not in this plan

- Per-class coverage, a second α, or any other analysis listed as pending in the dissertation.
- Any new model run, event or sensor.

## Changes to this plan

None yet.
