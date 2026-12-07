import { readFile, mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const [input, folder, modulePath, preview] = process.argv.slice(2);
const { Presentation, PresentationFile } = await import(
  modulePath ? pathToFileURL(join(modulePath, "dist", "artifact_tool.mjs")).href : "@oai/artifact-tool"
);
const content = JSON.parse(await readFile(input, "utf8"));
const deck = Presentation.create({ slideSize: { width: 1280, height: 720 } });
const navy = "#10283F";
const teal = "#007D74";
const white = "#FFFFFF";

function box(slide, name, left, top, width, height, fill = "none", geometry = "rect") {
  return slide.shapes.add({ name, geometry, position: { left, top, width, height }, fill,
    line: { fill: "none", width: 0 } });
}
function words(slide, name, value, left, top, width, height, style) {
  const shape = box(slide, name, left, top, width, height, "none", "textbox");
  shape.text = value;
  shape.text.style = { typeface: "Arial", fontSize: "19pt", color: navy, ...style };
}
for (const [index, entry] of content.entries()) {
  const slide = deck.slides.add();
  slide.background.fill = index ? "#F7F9FA" : navy;
  if (!index) {
    box(slide, "Cover accent", 72, 162, 123, 6, "#5ED3BC");
    words(slide, "Title", entry.title, 68, 198, 1080, 142,
      { fontSize: "52pt", bold: true, color: white });
    words(slide, "Subtitle", entry.subtitle, 72, 400, 1050, 108,
      { fontSize: "24pt", color: "#DCEDEB" });
  } else {
    words(slide, "Title", entry.title, 61, 50, 1162, 70, { fontSize: "33pt", bold: true });
    words(slide, "Subtitle", entry.subtitle, 65, 125, 1148, 56, { color: "#47657A" });
    const exhibit = entry.figure || entry.chart;
    const textX = exhibit ? 835 : 82;
    const textWidth = exhibit ? 365 : 1070;
    for (const [line, body] of entry.body.entries()) {
      box(slide, "List mark", textX - 13, 227 + line * 113, 5, 26, teal);
      words(slide, "Evidence", body, textX, 215 + line * 113, textWidth, 106,
        { fontSize: exhibit ? "19pt" : "23pt" });
    }
    if (entry.figure) {
      slide.images.add({ blob: await readFile(join(folder, "verified_figures", entry.figure)),
        contentType: "image/png", fit: "contain", position: { left: 63, top: 203, width: 745, height: 404 } });
    }
    if (entry.chart) {
      slide.charts.add("bar", { position: { left: 63, top: 203, width: 745, height: 398 },
        categories: ["Raw logistic", "Residual logistic"],
        series: [{ name: "Average precision", values: entry.chart, fill: teal }],
        hasLegend: false, yAxis: { min: 0, max: Math.max(0.12, Math.max(...entry.chart) * 1.25) },
        title: "Average precision" });
    }
    words(slide, "Page", String(index + 1), 1172, 667, 46, 29, { fontSize: "11pt", color: "#47657A" });
  }
  slide.speakerNotes.text = entry.notes;
}
await mkdir(preview, { recursive: true });
const file = await PresentationFile.exportPptx(deck);
await file.save(join(folder, "presentation.pptx"));
for (const [index, slide] of deck.slides.items.entries()) {
  const image = await deck.export({ slide, format: "png", scale: 0.65 });
  await writeFile(join(preview, `slide-${String(index + 1).padStart(2, "0")}.png`),
    new Uint8Array(await image.arrayBuffer()));
}
