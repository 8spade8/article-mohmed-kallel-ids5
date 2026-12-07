# Data

The published statement offers the original port records on request, and the authors also released the inverter overtemperature case study on Zenodo (10.5281/zenodo.17491864, CC BY 4.0). The repository now carries a real-data track (`REAL_ZENODO`) on that release alongside the synthetic and public-UCI tracks. See `docs/zenodo_data_card.md`.

- `data/raw/zenodo_17491864/` holds the verified release: one 25,475-row CSV, its record JSON, and SHA-256/MD5 checks enforced by `src.zenodo.acquire()`. The archive contains no code, no fold assignments and no hydraulic pressure stream.
- Synthetic T2 minute telemetry, T1 splits and hydraulic examples are stored beside the experiment outputs. The full hydraulic episodes are reproducible from the seed and configuration.
- UCI 447 is a separate, licensed laboratory benchmark. See the external data card and protocol for acquisition, license, labels and splits.
- Machine, incident and simulation internals are retained for evaluation. Model features use an explicit allow-list. The metadata-only diagnostic intentionally tests excluded fields; the Zenodo `position_fraction` control does the same for row order.
