# Smart-port predictive maintenance

The project audits Aslam et al. (Sensors, 2025), independently implements hydraulic and inverter methods, and tests a causal temperature residual for inverter early warning. The publisher directs data requests to the corresponding author. The public search located no matched source code or original telemetry. The analysis therefore combines a paper audit, SMOKE simulations and a separate public hydraulic rig.

The published hydraulic counts give 11.11% precision and 83.33% recall. In the joint machine and time holdout, the residual model had AP 0.110, versus 0.141 for raw logistic and 0.117 for combined features without residuals. The residual-minus-raw paired interval is [-0.108, +0.070]. The ranking evidence is weak.

Elapsed time alone reached mean AP 0.085. Across 3 sets of permuted training labels, mean AP across seeds had median 0.055 and a descriptive 5th–95th percentile range of 0.052–0.064. In 0 of 3 repeats, the shuffled-label baseline matched or exceeded residual AP.

On UCI 447, raw and phase/load-residual AP were 1.000 and 1.000. Balanced accuracy was 0.997 and 1.000 at the frozen 0.5 operating point. This experiment concerns current leakage in one rig.

| Purpose | File |
|---|---|
| Submit | [Research report](research_report.pdf), [editable Word version](research_report.docx) |
| Present | [PowerPoint](presentation.pptx), [PDF](presentation.pdf), [offline slides](presentation.html), [oral script](oral_script.md) |
| Demonstrate | [Offline dashboard](dashboard/index.html), [animations](animations/), [schemas](schemas/) |
| Study | [Defense guide](defense_guide.md), [code and concepts](step_by_step_guide.md), [notebooks](notebooks/) |
| Rerun | [Reproducibility guide](reproducibility_guide.md) |
| Check evidence | [Results](results_summary.csv), [verification](verification_report.md), repository predictions |
| Review the revision | [Self-review and corrections](revision_review.md) |

Open the dashboard directly in a browser. Keep the folder structure when moving the HTML files. Run the notebooks from the complete workspace with Python dependencies installed.
