# Experiment registry

| Workstream | Evidence | Registration |
|---|---|---|
| Article numerical audit | PAPER_RECOMPUTED | Recompute only from visible evidence and record assumptions |
| Hydraulic and inverter baseline variants | SYNTHETIC_BASELINE | Compare on pinned simulation data and splits |
| Causal residual and alert policy | SYNTHETIC_CONTRIBUTION | Control feature/model and policy changes separately |
| Eurogate Limassol release | REAL_ZENODO | Verified download, paper split, grouped incidents, residual ablation and position control |
| UCI 447 hydraulic cycles | PUBLIC_UCI_447 | Ordered single-rig state detection |

Real-data records: `outputs/standard/zenodo/summary.json`, `outputs/standard/zenodo/r1_models.csv`, `r2_ablation.csv`, `bootstrap.csv`, `shuffle.csv`, `stress.csv`, `latency.csv`, `importance.csv`, `replay.csv`, `predictions/`, and `outputs/standard/audit/zenodo_audit.json`. The per-run records and prediction files are the executable experiment registry. Record execution outcomes in PROJECT_STATUS.md.
