"""Generate local submission and teaching files from recorded experiments."""
import argparse
import html
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from nbclient import NotebookClient
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from delivery_content import ROOT, avg, control_summary, deck, evidence, event_summary, groups, read_json, report, situation, zenodo_numbers, zenodo_ready
from visual_evidence import DEMONSTRATIONS, animations, figures, schemas, supplemental_figures, zenodo_animation

sys.path.insert(0, str(ROOT))


def text_file(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")


def libreoffice(files, folder):
    program = os.environ.get("PORT_RESEARCH_SOFFICE") or shutil.which("soffice")
    if not program:
        candidate = Path("C:/Program Files/LibreOffice/program/soffice.com")
        program = str(candidate) if candidate.is_file() else None
    if not program:
        raise FileNotFoundError("Install LibreOffice or set PORT_RESEARCH_SOFFICE for PDF rendering.")
    with tempfile.TemporaryDirectory(prefix="port-research-lo-") as profile:
        subprocess.run([program, f"-env:UserInstallation={Path(profile).as_uri()}", "--headless",
                        "--convert-to", "pdf", "--outdir", str(folder), *map(str, files)], check=True)
    for file in files:
        if not (folder / (file.stem + ".pdf")).is_file():
            raise RuntimeError(f"LibreOffice did not render {file}")


def add_table(doc, rows):
    if len(rows) < 2:
        return
    table = doc.add_table(rows=0, cols=len(rows[0]))
    table.style = "Light Shading Accent 1"
    for i, row in enumerate(rows):
        target = table.add_row()
        if i == 0:
            target._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        target._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for cell, value in zip(target.cells, row):
            cell.text = str(value)
            for run in cell.paragraphs[0].runs:
                run.font.size = Pt(10)


def build_report(folder, data, profile):
    doc = Document()
    doc.core_properties.title = "Predictive maintenance at smart ports"
    for tag in ("Normal", "Title", "Subtitle", "Heading 1", "Caption"):
        style = doc.styles[tag]
        style.font.name = "Times New Roman"
        style.font.color.rgb = RGBColor.from_string("182438")
    normal = doc.styles["Normal"]
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 1.1
    normal.paragraph_format.space_after = Pt(6)
    for border in doc.styles["Title"].element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"), "nil")
    section = doc.sections[0]
    footer = section.footer.paragraphs[0]
    footer.alignment = 1
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    doc.add_heading("Predictive maintenance at smart ports", 0)
    doc.add_paragraph("Article audit, reimplementation and controlled early-warning experiments", style="Subtitle")
    doc.add_paragraph(f"Engineering research project, {profile.upper()} evidence", style="Subtitle")
    for heading, paragraphs in report(data, profile):
        doc.add_heading(heading, level=1)
        for paragraph in paragraphs:
            doc.add_paragraph(paragraph)
        if heading.startswith("2."):
            for name in ("01_paper_confusion.png",):
                doc.add_picture(str(folder / "verified_figures" / name), width=Inches(4.5))
            doc.add_paragraph("Figure 1. Published hydraulic counts, independently transcribed and checked [1, Table 1].",
                              style="Caption")
        if heading.startswith("6.") and data.get("zenodo_audit"):
            incidents = data["zenodo_audit"]["per_incident"]
            add_table(doc, [["Incident", "Rows", "Unique", "Normal", "Faulty", "Fault share"]] +
                      [[item["incident"], f"{item['rows']:,}", f"{item['unique_rows']:,}", f"{item['normal']:,}",
                        f"{item['faulty']:,}", f"{item['prevalence']:.3f}"] for item in incidents])
            doc.add_paragraph("Table 3. Released rows per incident after SHA-256 verification.", style="Caption")
            for name, caption in [
                ("12_zenodo_label_order.png", "Figure 5. One contiguous fault block then one normal block per incident."),
                ("13_zenodo_reproduction.png", "Figure 6. Published Table 4 values against recomputation on the release."),
                ("15_zenodo_ablation.png", "Figure 7. Residual ablation and the row-position control."),
            ]:
                path = folder / "verified_figures" / name
                if path.is_file():
                    doc.add_picture(str(path), width=Inches(5.9))
                    doc.add_paragraph(caption, style="Caption")
        if heading.startswith("7."):
            add_table(doc, [["Seed", "Raw AP", "Residual AP", "Paired difference"]] + [
                [s["seed"], f"{s['raw']:.3f}", f"{s['residual']:.3f}", f"{s['residual']-s['raw']:+.3f}"]
                for s in data["main"]["seeds"]])
            for comparison, (low, high) in data["intervals"].items():
                doc.add_paragraph(f"The 95% paired machine bootstrap interval for residual minus {comparison} AP "
                                  f"was [{low:+.4f}, {high:+.4f}]. The interval conditions on the simulated seed cohorts.")
            combined = groups(data, "T2", "joint")["logistic_combined"]
            doc.add_paragraph(f"The combined features without residuals had AP {avg(combined, 'average_precision')}. "
                              "This ablation isolates the residual family from other feature changes.")
            for name, caption in [
                ("02_paired_average_precision.png", "Figure 2. Paired AP, synthetic joint inverter holdout."),
                ("03_robustness.png", "Figure 3. AP under held-out sensor and operating shifts."),
                ("04_hydraulic_alarm_tradeoff.png", "Figure 4. Mean precision and recall under simulated hydraulic rules."),
            ]:
                path = folder / "verified_figures" / name
                if path.is_file():
                    doc.add_picture(str(path), width=Inches(5.75))
                    doc.add_paragraph(caption, style="Caption")
            doc.add_paragraph("Table 2. Nominal joint T2 alerts, arithmetic averages of defined seed metrics.", style="Caption")
            add_table(doc, event_summary(data))
            for task, protocol in (("T1", "paper_incident_test"), ("H1", "episode")):
                doc.add_paragraph(f"Table. {task} mean point metrics from nominal synthetic runs.", style="Caption")
                rows = [[name, avg(results, "average_precision"), avg(results, "f1"), avg(results, "coverage")]
                        for name, results in groups(data, task, protocol).items()]
                add_table(doc, [["Model", "AP", "F1", "Coverage"], *rows])
        if heading.startswith("8.") and data["edge"]:
            latency = {}
            for row in data["edge"]:
                latency.setdefault(row["model"], []).append(row)
            add_table(doc, [["Features", "Median ms", "P95 ms"]] +
                      [[name, avg(rows, "median_ms"), avg(rows, "p95_ms")] for name, rows in latency.items()])
    file = folder / "research_report.docx"
    doc.save(file)
    libreoffice([file], folder)
    summary_styles = getSampleStyleSheet()
    summary_styles["Title"].alignment = TA_CENTER
    summary = SimpleDocTemplate(str(folder / "executive_summary.pdf"))
    h = data["main"]
    abstract = report(data, profile)[0][1][0]
    executive = [Paragraph("Smart-port maintenance research", summary_styles["Title"]), Spacer(1, 15),
                 Paragraph(abstract, summary_styles["BodyText"]), Spacer(1, 14)]
    executive_points = [("Hydraulic audit", "The paper matrix contains 5 true alerts, 40 false alerts and 1 missed anomaly."),
                        ("Controlled early warning", f"Mean AP difference {h['delta']:+.3f} across {len(h['seeds'])} simulator seeds.")]
    if zenodo_ready(data):
        real = zenodo_numbers(data)
        executive_points.append(("Released field telemetry",
                                 f"Raw AP {real['raw_ap']:.3f}, causal residual AP {real['residual_ap']:.3f}, "
                                 f"position-only control AP {real['position_ap']:.3f} on {real['unique']:,} distinct records."))
    executive_points += [("Public benchmark", situation(data)[1]),
                         ("Next evidence", "Evaluate on held-out field assets with independent incident timelines and target-device timing.")]
    for title, body in executive_points:
        executive += [Paragraph(title, summary_styles["Heading2"]), Paragraph(body, summary_styles["BodyText"])]
    summary.build(executive)


CSS = """
:root{color-scheme:light;--ink:#10283f;--muted:#47657a;--accent:#007d74;--paper:#f4f8f8;--rule:#cfdedc}
*{box-sizing:border-box}body{background:var(--paper);color:var(--ink);margin:0;font:16px/1.55 system-ui,sans-serif}
main{width:min(1110px,94vw);margin:0 auto;padding:45px 0 72px}h1,h2,h3{line-height:1.15}
h1{font-size:clamp(2.1rem,6vw,4rem);letter-spacing:-.045em;margin:.3em 0}
h2{font-size:1.65rem;margin-top:1.65em}p{max-width:78ch}small{color:var(--muted)}
a{color:#00675f}img{max-width:100%;height:auto}.card{background:white;border:1px solid var(--rule);padding:1.2rem;margin:1.2rem 0}
label{display:inline-grid;gap:.25rem;margin:0 .8rem .7rem 0}select,button{font:inherit;padding:.45rem;border:1px solid var(--rule);border-radius:4px;background:white;color:var(--ink)}
button{cursor:pointer}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{text-align:left;padding:.45rem;border-bottom:1px solid var(--rule)}th{font-size:.9rem}
.scroll{overflow:auto}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:1rem}.tag{color:var(--accent);font-weight:700;letter-spacing:.08em;text-transform:uppercase}
.nav{display:flex;flex-wrap:wrap;gap:1.2rem}section[hidden]{display:none}progress{width:100%;accent-color:var(--accent)}:focus-visible{outline:3px solid #1c7594;outline-offset:2px}
"""


def html_document(title, body):
    return f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title><style>{CSS}</style><main>{body}</main></html>'


def build_dashboard(folder, data, profile):
    h = data["main"]
    dashboard = folder / "dashboard"
    combined = groups(data, "T2", "joint")["logistic_combined"]
    rows = data["results"]
    payload = json.dumps(rows, ensure_ascii=True).replace("<", "\\u003c")
    event_cards = "".join(f"<tr>{''.join(f'<td>{html.escape(str(x))}</td>' for x in line)}</tr>"
                          for line in event_summary(data)[1:])
    gallery = "".join(f'<details class="card"><summary>{html.escape(title)}</summary>'
                      f'<p>{html.escape(caption)}</p><button type="button" class="play" data-src="../animations/animation_{i:02}.gif">Play animation</button><div></div></details>'
                      for i, (title, caption) in enumerate(DEMONSTRATIONS, 1))
    if zenodo_ready(data):
        real = zenodo_numbers(data)
        replay = json.dumps(data["zenodo_replay"], ensure_ascii=True).replace("<", "\\u003c")
        zenodo_block = f'''
<section id="zenodo"><h2>Real Eurogate (Zenodo)</h2>
<p class="tag">REAL_ZENODO</p>
<p>Zenodo 10.5281/zenodo.17491864 (CC BY 4.0). The CSV, MD5 and SHA-256 are verified before modelling. All 21 published features are present and `H3InverterTemperature` is absent, as the forensic audit predicted.</p>
<div class="grid"><div class="card">Rows<h2>{real['rows']:,}</h2></div><div class="card">Distinct records<h2>{real['unique']:,}</h2></div><div class="card">Exact duplicates<h2>{real['duplicate_share']:.1%}</h2></div><div class="card">Position-only AP<h2>{real['position_ap']:.3f}</h2></div></div>
<p>Each incident is one faulty block followed by one normal block. There is no normal-to-faulty transition, so early warning is not evaluable on this slice; the release supports current-state detection only.</p>
<img src="../verified_figures/12_zenodo_label_order.png" alt="Label runs by row order for each incident">
<img src="../verified_figures/11_zenodo_inventory.png" alt="Released rows, unique records and prevalence by incident">
<h3>Reconciliation with the paper</h3><p>Random-forest accuracy {real['rf_accuracy']:.3f} against {real['rf_accuracy_published']:.3f} published, with recall {real['rf_recall']:.3f} against {real['rf_recall_published']:.3f}. The release is the same case study but not an exact row-level copy.</p>
<img src="../verified_figures/13_zenodo_reproduction.png" alt="Published Table 4 values against recomputation">
<h3>Residual ablation and controls</h3><p>Raw AP {real['raw_ap']:.3f}, causal residual AP {real['residual_ap']:.3f}, position-only control AP {real['position_ap']:.3f}. The residual-minus-raw cluster-bootstrap interval is [{real['ci_low']:+.3f}, {real['ci_high']:+.3f}] over six incidents. On this release the causal residual adds no measurable average precision.</p>
<img src="../verified_figures/15_zenodo_ablation.png" alt="Residual ablation and row-position control">
<h3>Inspect archived incident 5</h3>
<p>The slider follows the released row order. The CSV provides no elapsed time.</p>
<label>Archived observation <input id="real-position" type="range" min="0" max="{len(data['zenodo_replay'])-1}" value="0"></label>
<p><output id="real-values" for="real-position" aria-live="polite"></output></p>
<details class="card"><summary>Real telemetry replay</summary><button type="button" class="play" data-src="../animations/real_eurogate_replay.gif">Play animation</button><div></div></details>
<h3>Held-out sensor stress tests</h3>
<img src="../verified_figures/fig_zenodo_stress_tests.png" alt="Average precision by corruption, comparing frozen raw and residual models">
<script id="real-rows" type="application/json">{replay}</script>
<script>
const realSlider = document.getElementById("real-position");
const realRows = JSON.parse(document.getElementById("real-rows").textContent);
function inspectRealRow() {{
    const row = realRows[Number(realSlider.value)];
    const reading = key => Number(row[key]).toFixed(2);
    document.getElementById("real-values").textContent =
        `Row ${{row.position}} · ${{row.label === "1" ? "Faulty" : "Normal"}} · Observed ${{reading("observed")}} °C · Expected ${{reading("expected")}} °C · Residual ${{reading("residual")}} °C · Fault score ${{reading("score")}}`;
}}
realSlider.addEventListener("input", inspectRealRow);
inspectRealRow();
</script>
</section>'''
    else:
        zenodo_block = '<section id="zenodo"><h2>Released field telemetry</h2><p>Real-data track not built for this profile.</p></section>'
    body = f'''
<div class="tag">{profile.upper()} research evidence</div><h1>Smart-port maintenance lab</h1>
<p>Inspect the article audit, the released Eurogate Limassol telemetry, hydraulic anomaly detection, inverter early warning, incident alert trade-offs, and the independent UCI rig.</p>
<nav class="nav"><a href="#audit">Article audit</a><a href="#zenodo">Real Eurogate (Zenodo)</a><a href="#results">Experiments</a><a href="#policy">Alert policy</a><a href="#demo">Animations</a><a href="../presentation.html">Presentation</a></nav>
<div class="grid"><div class="card">Raw AP<h2>{h['raw']:.3f}</h2></div><div class="card">Combined AP without residuals<h2>{avg(combined, 'average_precision')}</h2></div><div class="card">Residual AP<h2>{h['residual']:.3f}</h2></div></div>
<p>{html.escape(control_summary(data))}</p>
<section id="audit"><h2>Article audit</h2><p>Five true positives and forty false positives yield 11.11% precision. The published hydraulic threshold of 1.5 exceeds the unitless range of the literal CDF statistic.</p><img src="../verified_figures/01_paper_confusion.png" alt="Hydraulic confusion matrix from Aslam et al. Table 1"></section>
{zenodo_block}
<section id="results"><h2>Recorded experiments</h2><div class="card"><div id="filters"></div><p id="count" aria-live="polite"></p><div class="scroll"><table><thead><tr><th>Evidence</th><th>Task</th><th>Protocol</th><th>Scenario</th><th>Seed</th><th>Model</th><th>AP</th><th>F1</th></tr></thead><tbody id="rows"></tbody></table></div></div>
<img src="../verified_figures/03_robustness.png" alt="Average precision under test-time sensor corruption">
<h3>Independent public hydraulic benchmark</h3><p>{html.escape(situation(data)[1])}</p></section>
<section id="policy"><h2>Inverter alert trade-offs</h2><p>Nominal joint test fleet. Replay follows each monitored episode until onset or episode closure. Lead summarizes matched incidents only.</p><div class="scroll"><table><thead><tr><th>Model and policy</th><th>Recall</th><th>Precision</th><th>False/h</th><th>Median lead (min)</th></tr></thead><tbody>{event_cards}</tbody></table></div></section>
<section id="demo"><h2>Illustrative animations</h2>{gallery}</section>
<script id="payload" type="application/json">{payload}</script>
<script>
const rows=JSON.parse(document.getElementById("payload").textContent);
const filters=document.getElementById("filters"), slots={{}};
for(const key of ["task","protocol","scenario","seed","model"]){{
 const label=document.createElement("label"), select=document.createElement("select");
 label.append(key[0].toUpperCase()+key.slice(1),select); filters.append(label);slots[key]=select;
 select.append(new Option("All",""));for(const value of [...new Set(rows.map(r=>r[key]))].sort()) select.append(new Option(value,value));
 select.addEventListener("change",draw);
}}
slots.task.value="T2";slots.protocol.value="joint";slots.scenario.value="nominal";
function draw(){{
 const chosen=rows.filter(row=>Object.entries(slots).every(([k,s])=>!s.value||row[k]===s.value));
 document.getElementById("count").textContent=chosen.length+" matching results";
 const target=document.getElementById("rows");target.replaceChildren();
 for(const row of chosen){{const tr=target.insertRow();for(const key of ["evidence","task","protocol","scenario","seed","model","average_precision","f1"]){{
 const cell=tr.insertCell();const value=row[key];cell.textContent=!value?"Unavailable":["average_precision","f1"].includes(key)?Number(value).toFixed(3):value;
 }}}}
}}
draw();
document.querySelectorAll(".play").forEach(button=>button.addEventListener("click",()=>{{
 const target=button.nextElementSibling;if(target.firstChild){{target.replaceChildren();button.textContent="Play animation";return;}}
 const img=new Image();img.alt=button.parentElement.firstElementChild.textContent;img.src=button.dataset.src;target.append(img);button.textContent="Stop animation";
}}));
</script>'''
    text_file(dashboard / "index.html", html_document("Smart-port maintenance lab", body))


def artifact_tool():
    """Locate the @oai/artifact-tool package used to build the PowerPoint."""
    module = os.environ.get("PORT_RESEARCH_ARTIFACT_TOOL", "")
    if module:
        return module
    candidates = []
    poppler = shutil.which("pdftoppm")
    if poppler:
        candidates.extend(parent / "node/node_modules/@oai/artifact-tool" for parent in Path(poppler).parents)
    candidates.extend((
        ROOT / "node_modules/@oai/artifact-tool",
        Path.cwd() / "node_modules/@oai/artifact-tool",
    ))
    candidates.extend(Path.home().glob(".cache/*/*/dependencies/node/node_modules/@oai/artifact-tool"))
    for candidate in candidates:
        if (candidate / "package.json").is_file():
            return str(candidate)
    return ""


def build_deck(folder, data, profile):
    slides = deck(data, profile)
    renders = folder.parent / "outputs/verification/slide_renders" if folder.parent == ROOT else folder / ".slide_renders"
    renders.mkdir(parents=True, exist_ok=True)
    slide_json = renders / "slide_content.json"
    text_file(slide_json, json.dumps(slides, ensure_ascii=False, indent=2))
    node = os.environ.get("PORT_RESEARCH_NODE") or shutil.which("node")
    module = artifact_tool()
    subprocess.run([node, str(ROOT / "scripts/build_deck.mjs"), str(slide_json), str(folder), module,
                    str(renders)], check=True)
    inspection = folder / "presentation.pptx.inspect.ndjson"
    if inspection.is_file():
        shutil.move(inspection, renders / inspection.name)
    libreoffice([folder / "presentation.pptx"], folder)
    sections = []
    for i, entry in enumerate(slides):
        note = f'<details><summary>Speaker notes</summary><p>{html.escape(entry["notes"])}</p></details>'
        figure = entry.get("figure") or ("02_paired_average_precision.png" if entry.get("chart") else None)
        exhibit = (f'<img src="verified_figures/{figure}" alt="{html.escape(entry["title"])} evidence">'
                   if figure else "")
        paragraphs = "".join(f"<li>{html.escape(value)}</li>" for value in entry["body"])
        sections.append(f'<section {"hidden" if i else ""}><h1>{html.escape(entry["title"])}</h1>'
                        f'<p>{html.escape(entry["subtitle"])}</p><ul>{paragraphs}</ul>{exhibit}{note}</section>')
    controls = ('<nav class="nav"><button id="prev">Previous</button><button id="next">Next</button>'
                '<span id="position" aria-live="polite"></span><a href="dashboard/index.html">Dashboard</a></nav>')
    navigation = """<script>let i=0;const s=[...document.querySelectorAll('section')];
function show(n){i=Math.max(0,Math.min(s.length-1,n));s.forEach((e,j)=>e.hidden=i!==j);
document.getElementById('position').textContent=(i+1)+' / '+s.length;document.getElementById('prev').disabled=i===0;
document.getElementById('next').disabled=i===s.length-1}
document.getElementById('prev').onclick=()=>show(i-1);document.getElementById('next').onclick=()=>show(i+1);
document.addEventListener('keydown',e=>{if(e.key==='ArrowRight')show(i+1);if(e.key==='ArrowLeft')show(i-1)});show(0)</script>"""
    text_file(folder / "presentation.html", html_document(slides[0]["title"], controls + "".join(sections) + navigation))
    write_oral_script(folder, slides)


def write_oral_script(folder, slides):
    text_file(folder / "oral_script.md", "# Oral presentation\n\nAllow approximately 8–10 minutes.\n\n" +
              "\n\n".join(f"## {i}. {slide['title']}\n\n{slide['subtitle']}\n\n{slide['notes']}\n\n"
                            + " ".join(slide["body"]) for i, slide in enumerate(slides, 1)))


NOTEBOOKS = [
    ("01_understanding_the_paper", "Compare the hydraulic and inverter questions.",
     "from src.audit_verifier import confusion_metrics\nconfusion_metrics(453, 40, 1, 5)"),
    ("02_mathematical_audit", "Derive precision TP/(TP+FP) and explain the CDF bound.",
     "from src.hydraulic import distribution_distances\ndistribution_distances([10, 11, 12], [12, 13, 14])"),
    ("03_hydraulic_physics_and_data", "Identify state and phase before interpreting pressure.",
     "from src.simulation import hydraulic_episode\nf = hydraulic_episode(42, 0, 2)\nf[['PM2','PM7','PM25','PM33']].describe()"),
    ("04_hydraulic_anomaly_detection", "Compare state-conditioned and pooled scores with equal held-out windows.",
     "m.query(\"task == 'H1'\").groupby('model')[['average_precision','coverage']].mean()"),
    ("05_inverter_thermal_simulation", "Explain heat input and cooling in the Euler temperature update.",
     "import numpy as np\nfrom src.simulation import thermal_episode\nf=thermal_episode(np.random.default_rng(42),0,'E','',0,120,None)\nf[['AmbientTemperature','H1InverterTemperature']].describe()"),
    ("06_original_machine_learning_models", "Identify the five article-inspired supervised classifiers.",
     "m.query(\"task == 'T1'\").groupby('model')[['average_precision','f1']].mean()"),
    ("07_data_leakage_and_validation", "Evaluate how partition choice and forbidden metadata can change scores.",
     "print(m[m.protocol.str.startswith('diagnostic')].groupby('protocol').average_precision.mean().to_string())\n"
     "controls=m[m.model.isin(['logistic_raw','logistic_elapsed_only','logistic_metadata']) & m.protocol.eq('joint') & m.scenario.eq('nominal')]\n"
     "controls.groupby('model').average_precision.mean()"),
    ("08_original_contribution", "Trace the residual T(observed) minus T(expected) and its added value.",
     "print(m.query(\"task == 'T2' and protocol == 'joint' and scenario == 'nominal'\").groupby('model').average_precision.mean().to_string())\n"
     "pd.read_csv(run/'permutations.csv').groupby('replicate').average_precision.mean().describe()"),
    ("09_explainability_and_robustness", "Use corruption results and coefficients without interpreting associations as causes.",
     "imp=pd.read_csv(run/'importance.csv')\nprint(imp.assign(magnitude=imp.coefficient.abs()).sort_values('magnitude',ascending=False).head(4).to_string(index=False))\nm.query(\"protocol == 'joint' and model in ['logistic_raw','logistic_residual']\").pivot_table(index='scenario',columns='model',values='average_precision')"),
    ("10_final_results", "Compare tasks within their own evidence groups and find the stored predictions.",
     "m.groupby(['task','evidence']).size().rename('executed model conditions')"),
    ("11_released_zenodo_telemetry", "Verify the Zenodo release, inspect its label ordering, and read the real-data results.",
     "import json\nz=json.load(open(run/'zenodo/summary.json'))\n"
     "print('rows', z['rows'], 'unique', z['unique_rows'])\n"
     "print('loio AP', {k: round(v['average_precision'],3) for k,v in z['r2_loio']['dedup'].items()})\n"
     "a=json.load(open(run/'audit/zenodo_audit.json'))\n"
     "print('duplicate share', round(a['duplicates']['duplicate_share'],3))\n"
     "raw=pd.read_csv(root/'data/raw/zenodo_17491864/inverter_overtemperature_dataset.csv')\n"
     "print(raw.shape)\n"
     "print(raw.groupby('Incident')['Failure/No Failure'].agg(['size','sum','mean']))"),
]


def notebooks(folder, output):
    target = folder / "notebooks"
    target.mkdir(exist_ok=True)
    run_path = Path(os.path.relpath(output, ROOT)).as_posix()
    for name, objective, code in NOTEBOOKS:
        notebook = nbformat.v4.new_notebook(cells=[
            nbformat.v4.new_markdown_cell(f"# {name[3:].replace('_', ' ').title()}\n\n**Learning objective**\n\n{objective}"),
            nbformat.v4.new_code_cell(
                f"from pathlib import Path\nimport sys\nimport pandas as pd\n"
                "root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'src').is_dir())\n"
                "sys.path.insert(0,str(root))\n"
                f"run = root / {run_path!r}\n"
                "m = pd.read_csv(run/'metrics.csv')"),
            nbformat.v4.new_code_cell(code),
            nbformat.v4.new_markdown_cell(
                "## Interpretation\n\nRead the task and protocol before comparing numbers. A row score describes a "
                "sample. An event score describes matching alerts and incidents. Use the article audit for published results "
                "and the causal residual comparison for the project's contribution. Avoid inferring field performance from simulated data."),
        ], metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
        NotebookClient(notebook, timeout=60, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
        nbformat.write(notebook, target / f"{name}.ipynb")


def results_summary(folder, output, data, profile):
    sources = []
    synthetic = pd.read_csv(output / "metrics.csv", float_precision="round_trip")
    synthetic["source_evidence"] = synthetic.pop("evidence")
    synthetic["evidence"] = "SYNTHETIC_STANDARD" if profile == "standard" else f"SYNTHETIC_{profile.upper()}"
    sources.append(synthetic)
    if zenodo_ready(data):
        from src.zenodo import PAPER_TABLE_4
        sources.append(pd.DataFrame([dict(values, evidence="PAPER_PUBLISHED", model=name,
                                          task="Paper Table 4", protocol="published test")
                                     for name, values in PAPER_TABLE_4.items()]))
        for stage, name in (("R1", "r1_models.csv"), ("R2", "r2_ablation.csv")):
            real = pd.read_csv(output / "zenodo" / name, float_precision="round_trip")
            real["task"] = stage
            real["protocol"] = real["regime"]
            run_keys = ["dataset", "regime", "model", "fold"]
            if stage == "R2":
                run_keys.insert(2, "feature_set")
            real["experiment_id"] = stage.lower() + "_" + real[run_keys].astype(str).agg("_".join, axis=1)
            real["prediction_file"] = "zenodo/predictions/" + real["experiment_id"] + ".csv.gz"
            sources.append(real)
    if data["external"] and profile != "smoke":
        sources.append(pd.DataFrame([dict(entry["test"], evidence="PUBLIC_UCI_447", model=name,
                                          task="Hydraulic pump leakage", protocol="ordered held-out cycles",
                                          prediction_file="../external/predictions.csv")
                                     for name, entry in data["external"]["models"].items()]))
    pd.concat(sources, ignore_index=True).to_csv(folder / "results_summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--delivery", type=Path, required=True)
    parser.add_argument("--profile", default="standard")
    parser.add_argument("--stage", default="all")
    options = parser.parse_args()
    folder, output = options.delivery.resolve(), options.input.resolve()
    stage = options.stage
    if read_json(output / "summary.json").get("profile") != options.profile:
        parser.error("The artifact profile must match the experiment summary.")
    folder.mkdir(parents=True, exist_ok=True)
    data = evidence(output)
    matrix = np.array(data["audit"]["confusion_matrices"]["hydraulic"]).reshape(2, 2)
    if stage in ("all", "visuals", "report", "dashboard", "presentation"):
        figures(folder / "verified_figures", data["results"], data["main"], matrix)
    if stage in ("all", "visuals", "presentation"):
        supplemental_figures(folder / "verified_figures", output, data)
    if stage in ("all", "visuals"):
        schemas(folder / "schemas")
    if stage in ("all", "animations", "dashboard"):
        animations(folder / "animations")
        zenodo_animation(folder / "animations", output / "zenodo/replay.csv")
    if stage in ("all", "dashboard"):
        build_dashboard(folder, data, options.profile)
    if stage in ("all", "notebooks"):
        notebooks(folder, output)
    if stage in ("all", "report"):
        build_report(folder, data, options.profile)
    if stage in ("all", "presentation"):
        build_deck(folder, data, options.profile)
    if stage in ("all", "guides"):
        results_summary(folder, output, data, options.profile)
        shutil.copyfile(ROOT / "docs/07_revision_review.md", folder / "revision_review.md")
        import student_guides
        student_guides.build(folder, data, options.profile)


if __name__ == "__main__":
    main()
