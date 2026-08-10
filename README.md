# JNSPS reproducibility supplement — final review round

This archive accompanies **A Feasibility-Filtered α-Cut Protocol for Benchmarking Constrained Nonlinear Solvers under Fuzzy Preference Regimes**.

## Contents
- `code/revised_benchmark_v2_archived.py`: executable code that generated the archived principal results.
- `code/revised_benchmark_v2_submission.py`: submission version with fail-fast HiGHS initialization and fully explicit Wilcoxon settings. These changes do not alter the archived successful initialization cases or the reported principal statistics.
- `data/fuzzy_triplets_and_fixed_quantiles.csv.gz`: 70,980 stored parameter cells, including every triangular `(l,m,u)` triplet and fixed quantile used by the three seed-indexed generators; deterministic dispatch capacities are included as degenerate triplets.
- `metadata/pcg64_states.jsonl`: initial, pre-fuzzy-block, and final PCG64 states for every domain/seed family.
- `data/normalization_envelopes.csv`: all 270 seed-by-alpha coefficient-derived normalization envelopes.
- `data/highs_initialization_audit.csv`: all 180 HiGHS initialization solves for export and dispatch; every solve returns SciPy status 0 and success=True.
- `metadata/model_generation_and_analysis_specification.json`: exact generation formulas, parameter ranges, tolerances, solver status rules, and statistical settings.
- `results/`: archived raw runs, reference cross-checks, decision-vector archive/index, size path, anchor analysis, and audit outputs.
- `results/principal_seed_inference_explicit.csv`: exact principal Wilcoxon and sign-test results.

## Principal statistical implementation
The inferential unit is the independent seed. For each domain, the nine alpha-by-preference strata are averaged within seed. The paired Wilcoxon call is `scipy.stats.wilcoxon(diff, zero_method="pratt", alternative="two-sided", method="exact", correction=False)` under SciPy 1.17.0. The 30 seed-level differences contain no zeros. An exact two-sided binomial sign test is also reported.

## Data repository field
Before journal upload, deposit this ZIP in the authors' chosen persistent repository and replace `DATA_REPOSITORY_DOI` in the manuscript with the repository DOI/URL. No repository identifier has been fabricated in this archive.
