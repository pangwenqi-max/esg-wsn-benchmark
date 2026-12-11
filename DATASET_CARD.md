# Dataset card — ESG-WSN urban benchmark instances and frontier archive

## 1. Dataset summary

| Field | Value |
|---|---|
| Name | ESG-WSN Urban Benchmark v1.0 |
| Version | 1.0 |
| Files | `data/fronts_urban.csv` (13,542 rows), `data/scenarios.csv`, `data/calibration_parameters.csv`, `data/reference_point.json`, `config/seeds.csv` |
| Task | Constrained three-objective optimisation (energy efficiency ↑, cost ↓, composite ESG score ↑) |
| Domain | Wireless sensor network deployment planning |
| Language / format | CSV (UTF-8, comma separated, header row), JSON |
| Size | ≈ 1.2 MB tabular data; 4.3 MB raw run archive |
| Licence | CC BY 4.0 (data), MIT (code) |

## 2. Motivation

The manuscript proposes an ESG-constrained allocation framework and reports that it reaches
100 % ESG feasibility at a hypervolume slightly below standard NSGA-II. Reviewers and editors
need to be able to check that claim without access to the authors' machines. Because the study
is a simulation, the "data" are the *instances* the optimiser operates on and the *frontier
archive* it returns. Both are released here.

**What this dataset is not.** It contains no sensor readings, no field measurements and no
third-party records. It is generated, not collected. Any downstream user must treat it as a
benchmark generator, not as empirical evidence about real networks.

## 3. Composition

### 3.1 `data/scenarios.csv`
One row per deployment scenario (urban, remote, industrial), 15 columns: candidate site count,
mean link distance, energy price, grid carbon intensity, labour and travel cost, minimum
coverage, minimum availability, data rate, ESG threshold, the three social weights, and the
source of the row. These are the values of Table 4 of the manuscript. Rows marked "Manuscript
Table 4" are modelling choices, except the urban energy price, which is consistent with the
US EIA 2025 commercial average.

### 3.2 `data/calibration_parameters.csv`
Sixteen constants of the analytical model with the value used, the unit, the value assumed in
the earlier draft, and the source or justification. Seven of them were replaced by published
figures during revision:

| Constant | Value | Source |
|---|---|---|
| `P_act_mW` | 6.6 mW | TelosB active mode, Hammoudeh et al., *Sensors* 2021, 21(22):7613, Table 1 |
| `P_slp_uW` | 20.1 µW | same table (power-saving mode) |
| `P_elec_mW` | 52.2 mW | CC2420 TX 17.4 mA at 3.0 V, RIOT OS TelosB documentation |
| `path_loss_exp` | 3.0 | urban microcell log-distance exponent 2.7–3.5 |
| `embodied_kg_per_node` | 1.4 kg CO₂-eq | Eliasson et al., arXiv:2105.02082 (IoT bottom-up LCA) |
| `mttr_hours` | 48 h | Di Rienzo et al., outdoor WSN reliability case study |
| `hardware_cost` | 99 USD | TelosB commercial price, *Sensors* 2021, Table 1 |

The remaining nine are model-internal design parameters (amplifier coefficient, e-waste mass
and recovery rate, MTBF, mission window, installation and maintenance cost, repair budget).
They are documented but not empirically calibrated, and results are conditional on them.

### 3.3 `data/fronts_urban.csv`
The final configuration set returned by every algorithm in every seed — the primary tabular
artefact of the study.

| Column | Meaning |
|---|---|
| `algorithm` | one of the nine implemented methods |
| `seed` | 1–30, identical seed value across algorithms (paired design) |
| `solution_id` | index within the returned set, 0-based |
| `N_nodes` | deployed node count (decision variable) |
| `duty_cycle` | node duty cycle in [0.05, 0.95] |
| `P_tx_mW` | transmission power in [1.0, 15.0] mW |
| `maintenance_months` | maintenance interval in [6, 24] months |
| `energy_efficiency_bits_per_J` | objective 1 (maximise) |
| `total_cost_usd_per_node_year` | objective 2 (minimise) |
| `S_E`, `S_S`, `S_G`, `S_ESG` | environmental, social, governance and composite scores in [0, 1] |
| `feasible` | 1 if the configuration satisfies the ESG threshold and service constraints |

### 3.4 `data/reference_point.json`
The ideal point (best observed value per objective) and the single global hypervolume
reference point. The same reference is applied to every algorithm and seed, so HV values are
comparable across rows of the reported table.

## 4. Generation process

1. A Latin hypercube sample of size 80 is drawn in the unit hypercube with
   `numpy.random.default_rng(seed)`, and decoded to `(N, δ, P_tx, M)` within the bounds of
   Table 2 (`code/nsga2.py`, `lhs()` and `decode()`).
2. Each individual is evaluated by the analytical model (`code/model.py`, Eqs. 1–17):
   energy, carbon, e-waste, the three ESG sub-scores, cost, efficiency and the constraint
   residuals.
3. Infeasible individuals are repaired by a finite-difference sensitivity step
   (Δδ = 0.02, ΔN = +1, at most `K_repair` = 10 steps) until the ESG threshold is met or the
   budget is exhausted.
4. Selection, crossover and mutation run for 120 generations with adaptive probabilities;
   the run stops earlier if hypervolume improves by less than 0.001 over 50 generations.
5. The final non-dominated, ESG-feasible set is released (up to 80 configurations; fewer when
   the feasible region is small — energy-only and cost-only baselines return 8 and 0).
6. HV, IGD, spread and feasibility are computed from the released set against the global
   reference; Wilcoxon/Holm, Friedman/Nemenyi and bootstrap-free t-CIs are computed across the
   30 paired seeds (`code/metrics.py`, `code/run_parallel.py`).

Randomness enters only through the seed. There is no shuffling of external records, no
train/test split (the task is optimisation, not supervised learning), and no data cleaning
step. "Pre-processing" here means instance generation plus objective normalisation for HV/IGD.

## 5. Uses

- Recomputing any statistic in the paper from the per-seed archive.
- Swapping the calibration constants for measured values and re-running the same protocol.
- Benchmarking additional constrained multi-objective algorithms on identical instances.
- Sensitivity analysis of the ESG threshold and weights (see `results/results_sensitivity.csv`).

## 6. Limitations

1. No empirical grounding beyond component constants; scenario geometry, thresholds and
   weights remain assumptions.
2. One scenario (urban) is covered by the released frontier archive. The remote and
   industrial results exist as aggregate tables only (`results/results_scenarios.csv`), because
   the industrial instance has no feasible region.
3. Hypervolume values depend on the declared reference point; comparisons with other papers
   must use a common reference.
4. The ablation is weakly informative for hypervolume (repair changes HV by < 0.001).

## 7. Ethics and compliance

No human subjects, no personal data, no animal data, no dual-use concern. All constants are
from public datasheets or open-access publications. No licence restriction applies to the
released files.

## 8. Maintenance

Corrections will be issued as new versions on Zenodo; the concept DOI always resolves to the
latest version. Contact: Jingsheng Dong (SUKD2401245@segi4u.my).
