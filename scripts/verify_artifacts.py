"""Independently recompute stored metrics and check the deliverable package."""
import argparse
import gzip
import hashlib
import json
import math
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import pymupdf
import nbformat
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, confusion_matrix

from delivery_content import ROOT, deck, evidence

sys.path.insert(0, str(ROOT))
from src.metrics import classification, event_metrics
from src.zenodo import ZENODO_FILE_SHA256, acquire, metrics as zenodo_metrics

STALE_CLAIMS = (
    r"no public (?:data exists|telemetry|dataset|data (?:were|was) (?:found|located|available))",
    r"no matching downloadable (?:data|telemetry|dataset)",
    r"no original telemetry",
    r"located no matched (?:data|telemetry|dataset)",
    r"(?:data|telemetry|dataset) (?:is |was |were )?unavailable through public",
)


def scan_stale_claims(folder):
    """Fail if a deliverable still asserts that no public telemetry exists."""
    paths = [*folder.rglob("*"), *ROOT.glob("*.md"), *(ROOT / "docs").rglob("*"),
             *(ROOT / "scripts").rglob("*"), *(ROOT / "src").rglob("*"),
             *(ROOT / "research/reproducibility").rglob("*")]
    hits, count = [], 0
    for path in paths:
        if not path.is_file() or path.resolve() == Path(__file__).resolve():
            continue
        ext = path.suffix.lower()
        if ext == ".pdf":
            with pymupdf.open(path) as document:
                text = " ".join(page.get_text() for page in document)
        elif ext in {".docx", ".pptx"}:
            with zipfile.ZipFile(path) as archive:
                members = [name for name in archive.namelist() if re.fullmatch(
                    r"word/document\.xml|ppt/(?:slides/slide|notesSlides/notesSlide)\d+\.xml", name)]
                text = " ".join(" ".join(ElementTree.fromstring(archive.read(name)).itertext()) for name in members)
        elif ext in {".md", ".html", ".py", ".mjs", ".ipynb"}:
            text = path.read_text(encoding="utf-8")
        else:
            continue
        count += 1
        text = " ".join(text.lower().split())
        for phrase in STALE_CLAIMS:
            if re.search(phrase, text):
                hits.append(f"{path}: {phrase}")
    assert not hits, "Stale access claims:\n" + "\n".join(hits)
    return count


def verify_zenodo(root, summary):
    """Recompute the real-data accounting and every archived R2 prediction."""
    audit_path = root / "audit/zenodo_audit.json"
    assert audit_path.is_file(), audit_path
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["evidence_category"] == "REAL_ZENODO"
    provenance = acquire(ROOT / "data/raw/zenodo_17491864", allow_download=False)
    assert audit["provenance"]["sha256"] == provenance["sha256"] == ZENODO_FILE_SHA256
    assert checksum(Path(provenance["metadata_path"])) == "0803b59ea2943f53bd9b2bbc2dec62574370edd9c5abf55dc89499cafded8067"
    assert audit["rows"]["total"] == 25475 and audit["rows"]["faulty"] == 7602
    assert audit["unique_rows"]["total"] == 2733
    assert audit["duplicates"]["exact_duplicate_rows"] == 22742
    assert len(audit["per_incident"]) == 6
    assert audit["structure"]["early_warning_feasible"] is False
    assert audit["columns"]["h3_inverter_temperature_present"] is False
    real = summary
    assert real["r2_loio"]["dedup"]["position_only"]["average_precision"] > 0.9
    for name in ("r1_models.csv", "r2_ablation.csv", "bootstrap.csv", "shuffle.csv", "stress.csv",
                 "latency.csv", "importance.csv", "replay.csv"):
        tagged = pd.read_csv(root / "zenodo" / name)
        assert set(tagged.evidence) == {"REAL_ZENODO"}, name
    checked = 0
    for track, name in (("r1", "r1_models.csv"), ("r2", "r2_ablation.csv")):
        table = pd.read_csv(root / "zenodo" / name, float_precision="round_trip")
        for row in table.itertuples(index=False):
            keys = [track, row.dataset, row.regime]
            if track == "r2":
                keys.append(row.feature_set)
            experiment = "_".join([*keys, row.model, str(row.fold)])
            path = root / "zenodo/predictions" / f"{experiment}.csv.gz"
            frame = pd.read_csv(path, float_precision="round_trip")
            assert frame.evidence.eq("REAL_ZENODO").all() and frame.experiment_id.eq(experiment).all()
            assert frame.row_id.is_unique and frame.predicted.eq(frame.score.ge(row.threshold)).all()
            if row.regime == "loio_grouped":
                assert frame.incident_id.eq(int(row.fold)).all()
            recomputed = zenodo_metrics(frame.y_true, frame.score, row.threshold)
            for key, value in recomputed.items():
                assert_metric(value, getattr(row, key), f"{experiment}.{key}")
            checked += 1
    stress = pd.read_csv(root / "zenodo/stress.csv").set_index(["scenario", "feature_set", "model"])
    scores = pd.read_csv(root / "zenodo/predictions/stress.csv.gz", float_precision="round_trip")
    assert scores.evidence.eq("REAL_ZENODO").all()
    for keys, frame in scores.groupby(list(stress.index.names)):
        values = zenodo_metrics(frame.y_true, frame.score)
        for key in ("average_precision", "f1"):
            assert_metric(values[key], stress.loc[keys, key], f"stress.{keys}.{key}")
    draws = pd.read_csv(root / "zenodo/bootstrap.csv", float_precision="round_trip")
    for dataset in ("dedup", "verbatim"):
        paired = []
        for feature in ("raw", "causal_residual"):
            pattern = f"r2_{dataset}_loio_grouped_{feature}_logistic_*.csv.gz"
            files = sorted((root / "zenodo/predictions").glob(pattern))
            assert len(files) == 6, pattern
            frames = [pd.read_csv(path, float_precision="round_trip") for path in files]
            paired.append(pd.concat(frames).set_index("row_id").sort_index())
        raw, residual = paired
        pd.testing.assert_frame_equal(raw[["y_true", "incident_id"]], residual[["y_true", "incident_id"]])
        observed = average_precision_score(residual.y_true, residual.score) - average_precision_score(raw.y_true, raw.score)
        recorded = summary["bootstrap"][f"{dataset}:causal_residual_minus_raw"]
        assert_metric(observed, recorded["observed"], f"{dataset}.observed_ap_difference")
        match = draws.dataset.eq(dataset) & draws.comparison.eq("causal_residual_minus_raw")
        assert int(match.sum()) == recorded["replicates"]
        np.testing.assert_allclose(draws.loc[match, "delta_ap"].quantile([.025, .975]), recorded["ci95"])
    return checked, audit

SOURCE = "Machine Learning-Based Predictive Maintenance at Smart Ports Using IoT Sensor Data (1).pdf"
SOURCE_HASH = "df43c915db2f3e585b2d99cd2d8d617c6f2038a8446c33e18b9a8452023d430c"


def checksum(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_metrics(output):
    results = pd.read_csv(output / "metrics.csv", float_precision="round_trip")
    assert results.experiment_id.is_unique and results.prediction_file.is_unique
    checked = 0
    for row in results.itertuples(index=False):
        with gzip.open(output / row.prediction_file, "rt", encoding="utf-8") as handle:
            frame = pd.read_csv(handle, dtype={"row_id": str}, float_precision="round_trip")
        if row.task == "T1" and row.model == "xgboost":
            # XGBoost emits float32 values. Restore that dtype after CSV decoding.
            frame["score"] = frame.score.astype("float32")
        assert frame.row_id.is_unique and frame.experiment_id.eq(row.experiment_id).all()
        assert len(frame) == row.total_rows
        data = frame.loc[frame.valid]
        assert len(data) == row.n
        matrix = confusion_matrix(data.y_true, data.predicted_label, labels=[0, 1]).ravel()
        assert list(matrix) == [row.tn, row.fp, row.fn, row.tp]
        assert frame.predicted_label.eq(frame.valid & frame.score.ge(row.threshold)).all()
        if data.y_true.nunique() == 2:
            assert math.isclose(average_precision_score(data.y_true, data.score), row.average_precision, abs_tol=1e-12)
        else:
            assert math.isnan(row.average_precision)
        metrics = classification(data.y_true, data.score, data.predicted_label, probability=row.task != "H1")
        for key, value in metrics.items():
            assert_metric(value, getattr(row, key), f"{row.experiment_id}.{key}")
        checked += 1
    return checked


def assert_metric(actual, recorded, field):
    if actual is None:
        assert pd.isna(recorded), field
    else:
        assert math.isclose(actual, recorded, rel_tol=1e-12, abs_tol=1e-12), field


def verify_replays(output, summary):
    events = pd.read_csv(output / "events.csv", float_precision="round_trip")
    details = pd.read_csv(output / "details.csv", keep_default_na=False, float_precision="round_trip")
    keys = ["task", "protocol", "scenario", "model", "seed", "policy"]
    assert not events.duplicated(keys).any() and len(events) == summary["event_results"]
    actual = details.set_index([*keys, "episode_id"]).sort_index()
    assert actual.index.is_unique
    eligible = {}
    warmup = summary["evaluation"]["thermal"]["warmup_minutes"]
    for seed in summary["config"]["seeds"]:
        telemetry = pd.read_csv(output / f"telemetry_t2_{seed}.csv.gz", low_memory=False)
        keep = (telemetry.partition.eq("test") & telemetry.elapsed_minute.ge(warmup)
                & (telemetry.fault_onset.lt(0) | telemetry.timestamp.lt(telemetry.fault_onset)))
        eligible[seed] = telemetry.loc[keep, ["row_id", "episode_id", "timestamp", "fault_onset"]].reset_index(drop=True)
    expected = []
    for name, group in events.groupby("replay_file"):
        replay = pd.read_csv(output / name, float_precision="round_trip")
        assert replay.row_id.is_unique
        head = group.iloc[0]
        if head.event_task == "T3":
            expected_replay = eligible[head.seed]
            pd.testing.assert_frame_equal(replay[list(expected_replay)], expected_replay)
            assert replay.valid.all() and replay.score.between(0, 1).all()
        for row in group.itertuples(index=False):
            metrics, records = event_metrics(replay, row.threshold, row.event_task,
                                             **json.loads(row.policy_parameters))
            for key, value in metrics.items():
                assert_metric(value, getattr(row, key), f"{name}.{row.policy}.{key}")
            expected.extend(dict(record, **{key: getattr(row, key) for key in keys}) for record in records)
    recomputed = pd.DataFrame(expected).set_index([*keys, "episode_id"]).sort_index()
    assert recomputed.index.equals(actual.index)
    for numeric in ("onset", "first_correct_alert", "false_alerts"):
        pd.testing.assert_series_equal(pd.to_numeric(actual[numeric]), recomputed[numeric], check_dtype=False)
    for field in ("matched", "eligible_event", "alert_starts"):
        if field == "alert_starts":
            for left, right in zip(actual[field], recomputed[field]):
                a = [float(x) for x in left.split(";")] if left else []
                b = [float(x) for x in right.split(";")] if right else []
                assert len(a) == len(b) and all(math.isclose(x, y, abs_tol=1e-8) for x, y in zip(a, b))
        else:
            pd.testing.assert_series_equal(actual[field], recomputed[field])
    return len(events), events.replay_file.nunique()


def render_and_verify(folder, render_dir, values):
    counts = {}
    for name in ("research_report", "executive_summary", "presentation"):
        document = pymupdf.open(folder / f"{name}.pdf")
        texts = []
        for i, page in enumerate(document, 1):
            value = page.get_text()
            assert len(value.strip()) >= 60, f"Empty or near-empty PDF page: {name}, {i}"
            texts.append(value)
            page.get_pixmap(matrix=pymupdf.Matrix(0.85, 0.85), alpha=False).save(
                render_dir / f"{name}-{i:02}.png")
        if name != "presentation":
            for value in values:
                assert value in "\n".join(texts), f"Missing {value} in {name}"
        counts[name] = len(texts)
    return counts


def manifest(folder, paths):
    return [{"path": p.relative_to(folder).as_posix(), "sha256": checksum(p),
             "bytes": p.stat().st_size} for p in sorted(paths)]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def archive_project(folder, output, artifact):
    if folder != ROOT / "delivery" or output != ROOT / "outputs/standard":
        return Path(shutil.make_archive(str(folder.parent / f"{folder.name}_package"), "zip",
                                        root_dir=folder.parent, base_dir=folder.name))
    roots = (
        folder, ROOT / "src", ROOT / "scripts", ROOT / "tests", ROOT / "configs", ROOT / "docs",
        ROOT / "research", ROOT / "data/data_cards", ROOT / "data/raw/zenodo_17491864",
        output, ROOT / "outputs/external",
    )
    files = [*ROOT.glob("*.md"), *ROOT.glob("*.txt"), *ROOT.glob("*.csv"),
             ROOT / ".gitignore", ROOT / "pyproject.toml", ROOT / "Makefile", ROOT / SOURCE,
             ROOT / "data/README.md", ROOT / "data/external/README.md", ROOT / "data/external/uci_447.zip",
             ROOT / "outputs/verification/adversarial_review.md", ROOT / "outputs/verification/browser.log",
             ROOT / "outputs/verification/browser_result.json",
             ROOT / "outputs/verification/revision_comparison.json",
             ROOT / "outputs/verification/environment.json", ROOT / "outputs/verification/visual_review.md"]
    for directory in roots:
        files.extend(p for p in directory.rglob("*") if p.is_file())
    archive = ROOT / "delivery_package.zip"
    with tempfile.TemporaryDirectory(prefix=".delivery-", dir=ROOT) as scratch:
        pending = Path(scratch) / archive.name
        with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_DEFLATED) as package:
            for file in sorted(set(files)):
                if (file.is_file() and "__pycache__" not in file.parts
                        and not file.name.endswith(".inspect.ndjson")
                        and ".slide_renders" not in file.parts
                        and "visual_verification" not in file.parts
                        and "repeat" not in file.parts):
                    package.write(file, file.relative_to(ROOT).as_posix())
            package.writestr("ARTIFACT_MANIFEST.json", json.dumps(
                {"status": "verified", "artifacts": artifact}, indent=2) + "\n")
        with zipfile.ZipFile(pending) as package:
            assert package.testzip() is None
            for entry in artifact:
                with package.open(entry["path"]) as member:
                    assert hashlib.file_digest(member, "sha256").hexdigest() == entry["sha256"], entry["path"]
        pending.replace(archive)
    return archive


def write_regeneration_manifest(root, folder, summary, records, zenodo_audit, content, scanned):
    """Record the inputs, commands and evidence files that regenerate this build."""
    inputs = {"source_pdf": {"path": SOURCE, "sha256": SOURCE_HASH}}
    zenodo_csv = ROOT / "data/raw/zenodo_17491864/inverter_overtemperature_dataset.csv"
    for key, path in (("zenodo_csv", zenodo_csv),
                      ("zenodo_record_metadata", zenodo_csv.with_name("record_17491864.json")),
                      ("uci_archive", ROOT / "data/external/uci_447.zip")):
        if path.is_file():
            inputs[key] = {"path": path.relative_to(ROOT).as_posix(), "sha256": checksum(path),
                           "bytes": path.stat().st_size}
    evidence = {}
    for name in ("summary.json", "metrics.csv", "zenodo/summary.json", "zenodo/r1_models.csv",
                 "zenodo/r2_ablation.csv", "zenodo/bootstrap.csv", "zenodo/shuffle.csv",
                 "zenodo/stress.csv", "zenodo/latency.csv", "zenodo/importance.csv",
                 "zenodo/replay.csv", "audit/zenodo_audit.json"):
        path = root / name
        if path.is_file():
            evidence[name] = {"sha256": checksum(path), "bytes": path.stat().st_size}
    commands = {}
    for record in records:
        if record["exit_code"] != 0:
            continue
        stage = re.sub(r"-\d+$", "", Path(record["log"]).stem)
        commands[stage] = {"stage": stage, "command": " ".join(record["command"])}
    commands = list(commands.values())
    results = {}
    if zenodo_audit:
        real = content["zenodo"]
        results = {
            "PAPER_PUBLISHED_rf_accuracy": real["reproduction_vs_table_4"]["RF"]["accuracy"]["published"],
            "REAL_ZENODO_paper_split_rf_accuracy": real["r1"]["verbatim_paper_split"]["random_forest"]["accuracy"],
            "REAL_ZENODO_naive_cv_rf_accuracy": real["r1"]["verbatim_naive_5fold"]["random_forest"]["accuracy"],
            "REAL_ZENODO_incident_holdout_rf_accuracy": real["r1"]["verbatim_loio_grouped"]["random_forest"]["accuracy"],
            "REAL_ZENODO_residual_minus_raw_pooled_ap": real["bootstrap"]["dedup:causal_residual_minus_raw"],
            "PAPER_RECOMPUTED_hydraulic_precision": content["audit"]["metrics"]["hydraulic"]["fault_precision"],
            f"SYNTHETIC_{summary['profile'].upper()}_joint_raw_and_residual_ap": {
                key: content["main"][key] for key in ("raw", "residual")},
        }
        if content["external"] and summary["profile"] != "smoke":
            results["PUBLIC_UCI_447_ap"] = {
                key: content["external"]["models"][key]["test"]["average_precision"]
                for key in ("raw", "phase_load_residual")}
    value = {
        "profile": summary["profile"],
        "seeds": summary.get("seeds") or summary.get("config", {}).get("seeds"),
        "commands": commands,
        "inputs": inputs,
        "evidence_files": evidence,
        "real_data": {"rows": zenodo_audit["rows"]["total"],
                      "distinct_rows": zenodo_audit["unique_rows"]["total"],
                      "duplicate_share": round(zenodo_audit["duplicates"]["duplicate_share"], 6),
                      "early_warning_feasible": zenodo_audit["structure"]["early_warning_feasible"]}
        if zenodo_audit else None,
        "headlines": results,
        "stale_claim_scan": {"scanned_files": scanned, "issues": 0},
        "deliverables": {"count": len([p for p in folder.rglob("*") if p.is_file()]),
                         "manifest": (folder / "delivery_manifest.json").relative_to(ROOT).as_posix()},
        "reproduce": [
            "python scripts/run_all.py --stage audit",
            "python scripts/run_all.py --stage external-benchmark",
            f"python scripts/run_all.py --stage zenodo --profile {summary['profile']}",
            f"python scripts/run_all.py --stage all --profile {summary['profile']}",
            "python scripts/run_all.py --stage verify --profile standard",
        ],
        "stale_claim_scan_scope": "Current delivery, research guides and source scripts. Prior output snapshots are excluded.",
    }
    write_json(root / "regeneration_manifest.json", value)
    return value


def main():
    if not __debug__:
        raise RuntimeError("Artifact verification requires assertions. Run Python without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--delivery", type=Path, required=True)
    args = parser.parse_args()
    root, folder = args.input.resolve(), args.delivery.resolve()
    assert checksum(ROOT / SOURCE) == SOURCE_HASH
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    assert all((root / path).is_file() for path in summary["output_files"])
    models = verify_metrics(root)
    assert models == summary["metrics"]
    policies, replay_files = verify_replays(root, summary)
    zenodo_count, zenodo_audit = 0, None
    if (root / "zenodo/summary.json").is_file():
        zenodo_summary = json.loads((root / "zenodo/summary.json").read_text(encoding="utf-8"))
        zenodo_count, zenodo_audit = verify_zenodo(root, zenodo_summary)
    content = evidence(root)
    values = [f"{content['main'][key]:.3f}" for key in ("raw", "residual")]
    expected = [
        "START_HERE.md", "research_report.docx", "research_report.pdf", "executive_summary.pdf",
        "presentation.pptx", "presentation.pdf", "presentation.html", "dashboard/index.html",
        "defense_guide.md", "oral_script.md", "step_by_step_guide.md", "reproducibility_guide.md",
        "original_contribution_summary.md", "results_summary.csv", "revision_review.md",
    ]
    for name in expected:
        assert (folder / name).stat().st_size > 0, name
    bundle = pd.read_csv(folder / "results_summary.csv")
    synthetic = bundle.loc[bundle.evidence.eq(f"SYNTHETIC_{summary['profile'].upper()}")]
    assert len(synthetic) == models
    if zenodo_audit:
        real_rows = bundle.loc[bundle.evidence.eq("REAL_ZENODO")]
        assert len(real_rows) == zenodo_count
        assert real_rows.experiment_id.is_unique and bundle.evidence.eq("PAPER_PUBLISHED").sum() == 5
        assert all((root / name).is_file() for name in real_rows.prediction_file)
    for name in ("dashboard/index.html", "presentation.html", "START_HERE.md"):
        page = (folder / name).read_text(encoding="utf-8")
        for value in values:
            assert value in page
    with zipfile.ZipFile(folder / "research_report.docx") as doc:
        xml = doc.read("word/document.xml").decode()
        assert all(value in xml for value in values)
    with zipfile.ZipFile(folder / "presentation.pptx") as ppt:
        slides = [name for name in ppt.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)]
        notes = [name for name in ppt.namelist() if re.fullmatch(r"ppt/notesSlides/notesSlide\d+\.xml", name)]
        expected_slides = len(deck(content, summary["profile"]))
        assert len(slides) == expected_slides and len(notes) == expected_slides
        slide_xml = "\n".join(ppt.read(name).decode() for name in slides)
        assert all(value in slide_xml for value in values)
    script = (folder / "oral_script.md").read_text(encoding="utf-8")
    headings = re.findall(r"^## (\d+)\. (.+)$", script, re.M)
    assert [int(number) for number, _ in headings] == list(range(1, expected_slides + 1))
    expected_deck = deck(content, summary["profile"])
    assert [title.strip() for _, title in headings] == [entry["title"] for entry in expected_deck]
    sections = re.split(r"^## \d+\. .+$", script, flags=re.M)[1:]
    for section, slide in zip(sections, expected_deck, strict=True):
        assert all(text in section for text in [slide["subtitle"], slide["notes"], *slide["body"]])
    notebooks = sorted((folder / "notebooks").glob("*.ipynb"))
    assert len(notebooks) == 11
    for path in notebooks:
        notebook = nbformat.read(path, as_version=4)
        cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
        assert all(cell.execution_count is not None for cell in cells)
        assert not any(out.output_type == "error" for cell in cells for out in cell.outputs)
        assert cells[-1].outputs
    animations = list((folder / "animations").glob("*.gif"))
    assert len(animations) == 7 + bool(zenodo_audit)
    for path in animations:
        with Image.open(path) as image:
            assert image.n_frames >= 30 and image.width == 800
    assert len(list((folder / "schemas").glob("*.svg"))) == 14
    scanned = scan_stale_claims(folder)
    render_dir = ROOT / "outputs/verification/pdf_renders" if folder == ROOT / "delivery" else root / "pdf_renders"
    render_dir.mkdir(parents=True, exist_ok=True)
    pages = render_and_verify(folder, render_dir, values)
    if content["external"]:
        uci_archive = ROOT / "data/external/uci_447.zip"
        if uci_archive.is_file():
            assert checksum(uci_archive) == content["external"]["dataset_sha256"]
        path = ROOT / "outputs/external/predictions.csv"
        external = pd.read_csv(path)
        assert len(external) > 0
        verify_external(external, content["external"])
    records_file = root / "commands/commands.jsonl"
    records = [json.loads(line) for line in records_file.read_text(encoding="utf-8").splitlines()] if records_file.is_file() else []
    test_runs = [record for record in records if "unittest" in record["command"] and record["exit_code"] == 0]
    test_line = ""
    if test_runs:
        local_log = records_file.parent / Path(test_runs[-1]["log"].replace("\\", "/")).name
        if local_log.is_file():
            result = local_log.read_text(encoding="utf-8")
            if match := re.search(r"Ran (\d+) tests", result):
                test_line = f"- Unit tests completed successfully ({match[1]} executed).\n"
    browser_log = ROOT / "outputs/verification/browser_result.json"
    browser_line = ""
    if folder == ROOT / "delivery" and browser_log.is_file():
        run = json.loads(browser_log.read_text(encoding="utf-8"))
        if (run["status"] == "passed" and run["dashboard_sha256"] == checksum(folder / "dashboard/index.html")
                and run["presentation_sha256"] == checksum(folder / "presentation.html")):
            browser_line = "- Offline browser checks covered result filters, animation controls, mobile width and slide navigation.\n"
    regeneration = write_regeneration_manifest(root, folder, summary, records, zenodo_audit, content, scanned)
    (folder / "verification_report.md").write_text(
        "# Verification report\n\n"
        f"- Source PDF SHA-256 matched the recorded value.\n"
        f"- Recomputed row metrics from {models} synthetic prediction files.\n"
        f"- Replayed {policies} policy evaluations from {replay_files} score files and reconciled episode logs.\n"
        "- Checked mean AP values across experiment data, Word, PDF, PowerPoint and HTML files.\n"
        f"- Rendered {sum(pages.values())} PDF pages across the three PDFs.\n"
        f"- Checked {len(notebooks)} executed notebooks, {len(animations)} animated GIFs and 14 schematic SVGs.\n"
        + (f"- Re-hashed the Zenodo release and recomputed {zenodo_count} real-data prediction files "
           f"({zenodo_audit['rows']['total']:,} rows, {zenodo_audit['unique_rows']['total']:,} distinct).\n"
           if zenodo_audit else "- Real-data track unavailable for this run.\n")
        + (f"- Stale-claim scan passed with zero issues across {scanned} current documents, webpages, notebooks and source files.\n" if scanned else "")
        + f"- Public rig predictions and metrics {'verified' if content['external'] else 'unavailable for this run'}.\n"
        f"{test_line}{browser_line}"
        f"- Wrote a regeneration manifest with {len(regeneration['commands'])} recorded commands and "
        f"{len(regeneration['evidence_files'])} evidence-file digests.\n"
        "- See the repository's outputs/verification directory for the adversarial review and visual evidence.\n",
        encoding="utf-8")
    delivery_manifest = folder / "delivery_manifest.json"
    paths = [p for p in folder.rglob("*") if p.is_file() and p != delivery_manifest
             and ".slide_renders" not in p.parts and not p.name.endswith(".inspect.ndjson")]
    real_paths = [root / "audit/zenodo_audit.json", root / "zenodo/summary.json",
                  *(root / "zenodo" / name for name in zenodo_summary["output_files"])] if zenodo_audit else []
    artifact_paths = [*paths, *real_paths, root / "summary.json", root / "regeneration_manifest.json",
                      *(root / name for name in summary["output_files"]), ROOT / SOURCE]
    write_json(delivery_manifest, {"artifacts": manifest(folder, paths)})
    root_manifest = manifest(ROOT, artifact_paths) if folder == ROOT / "delivery" and root == ROOT / "outputs/standard" else []
    archive = archive_project(folder, root, root_manifest)
    with zipfile.ZipFile(archive) as package:
        assert package.testzip() is None
    if root_manifest:
        write_json(ROOT / "ARTIFACT_MANIFEST.json", {"status": "verified",
                   "artifacts": [*root_manifest, *manifest(ROOT, [delivery_manifest, archive])]})
    print(f"Verified {models} synthetic prediction files, {len(paths)} deliverables, PDF page counts {pages}")


def verify_external(predictions, result):
    models = result["models"]
    for name, item in models.items():
        for split in ("validation", "test"):
            scored = predictions.loc[(predictions.experiment_id == f"E12-{name}") & (predictions.split == split)]
            bounds = result["splits"][split]
            assert scored.cycle_id.tolist() == list(range(bounds["cycle_first"], bounds["cycle_last"] + 1))
            assert scored.predicted.eq(scored.score.ge(item["threshold"])).all()
            metrics = classification(scored.label, scored.score, scored.predicted)
            for key, value in item[split].items():
                assert_metric(metrics[key], value, f"public:{name}.{split}.{key}")


if __name__ == "__main__":
    main()
