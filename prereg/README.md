# prereg

Pre-registration of the hypotheses and the decision rule, committed with date and hash before the first confirmatory training run.

OSF registration: to add (records the commit and SHA-256 of `preregistro.md`).

| File | What it fixes | Fixed on |
|---|---|---|
| `t2_criterios.md` | Selection criteria and thresholds for the second target set (T2), WorldFloods v2 | 2026-10-10 |
| `t2_janelas.md` | How the T2 maps are cut into 512 × 512 windows and which windows enter | 2026-10-10 |
| `piloto_lr.md` | Learning-rate grid of the pilot and the rule that picks one value per regime | 2026-10-11 |
| `piloto_sementes.md` | Pilot with two seeds of the frozen encoder against the released checkpoint, on the validation set only, to estimate the inputs of the minimum detectable effect | 2026-10-12 |
| `preregistro.md` | Hypotheses, decision rules, data, regimes, metrics, analysis plan, minimum detectable effect, preconditions, sensitivity analyses and deviation policy of the confirmatory study | 2026-10-19 |
| `desvios.md` | Deviations from `preregistro.md` and the date of the single confirmatory run | from 2026-10-24 |
| `plano_exploratorio.md` | Exploratory analyses E1 to E6, written after the confirmatory run and before computing any of them | 2026-10-25 |
| `plano_rq4.md` | Plan of RQ4 (Rio Grande do Sul, 2024-05-06), written before any model output on that area | 2026-10-31 |
| `plano_exploratorio_2.md` | Exploratory analyses E7 to E9 (CKA, mixed logistic model of error pixels, fragmentation index), written before computing any of them; amended on the same day, before any computation | 2026-11-19 |
| `plano_isomax.md` | Exploratory IsoMax+ arm in R1 with 3 seeds (E10), with the reasons for the variant, scales and scores, written before any code or training for it | 2026-11-22 |
| `plano_exploratorio_3.md` | Exploratory analysis E11: interval of the change of the unflagged error rate from the source test to the target, pooled and per event, with the reading of the wording fixed before the intervals exist | 2026-12-06 |
