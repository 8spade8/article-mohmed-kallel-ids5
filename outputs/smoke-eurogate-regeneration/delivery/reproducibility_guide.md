# Reproduce the benchmark

Use Python 3.12 for the recorded environment. From the project root:

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-lock.txt
.venv/Scripts/python scripts/run_all.py --profile smoke --delivery outputs/smoke/delivery
.venv/Scripts/python scripts/run_all.py --profile standard
.venv/Scripts/python scripts/run_all.py --stage test
.venv/Scripts/python scripts/run_all.py --stage verify
```

On Linux or macOS use `.venv/bin/python`. For PowerPoint and PDF rebuilding, install LibreOffice and set `PORT_RESEARCH_SOFFICE` if it is outside PATH. Deck generation uses Node and the Codex-bundled `@oai/artifact-tool`. Set `PORT_RESEARCH_ARTIFACT_TOOL` to the package path if automatic discovery fails. Use the dashboard, notebooks, or experiments independently if the deck dependency is unavailable.

The runner accepts `--seed`, `--output`, `--delivery`, `--stage` and `--force`. Use a separate output and delivery directory for new experiments. Use `--stage baseline` to run the full synthetic suite with the configured profile, including ablations and stress tests. Output directories retain predictions, split-related data, metrics, event details, logs and run settings. A rerun can reuse a matching fingerprint. Use a different output folder to verify a fresh execution.

UCI data are downloaded only when the archive is missing. The benchmark verifies the expected SHA-256 and reuses the local CC BY 4.0 archive. See the data card for provenance.

The Zenodo release (`data/raw/zenodo_17491864/`) is fetched on demand by `src.zenodo.acquire()`. Run `python -c "from pathlib import Path; from src.zenodo import acquire; print(acquire(Path('data/raw/zenodo_17491864')))"` to fetch or check the local cache. Use `Get-FileHash data/raw/zenodo_17491864/* -Algorithm SHA256` in PowerShell to verify both cached files against the data card. Run `python scripts/run_all.py --stage zenodo --profile standard --output outputs/zenodo-rerun` for a separate run with predictions and audit JSON. Use the full pipeline to build figures and deliverables. See `docs/zenodo_data_card.md` for the schema, duplicate structure and early-warning limits.
