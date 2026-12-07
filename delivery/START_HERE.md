# Smart-port predictive maintenance

The project audits Aslam et al. (Sensors, 2025), independently implements hydraulic and inverter methods, and tests a causal temperature residual for inverter early warning. The authors released the inverter case study on Zenodo (10.5281/zenodo.17491864, CC BY 4.0). We verify the download by SHA-256 and audit 25,475 rows (2,733 distinct). On that release the random-forest accuracy is 0.953 against 0.953 published, raw logistic AP is 1.000, causal residual AP is 0.998, and a row-position control reaches 0.976. The archive has no timestamps and orders each incident fault-first, so early warning is not evaluable there; the real-data result is current-state detection plus a negative finding for the residual contribution. The analysis therefore combines the paper audit, a verified real-data track, STANDARD simulations and a separate public hydraulic rig.

The published hydraulic counts give 11.11% precision and 83.33% recall. In the joint machine and time holdout, the residual model had AP 0.091, versus 0.087 for raw logistic and 0.089 for combined features without residuals. The residual-minus-raw paired interval is [-0.008, +0.026]. The ranking evidence is weak.

Elapsed time alone reached mean AP 0.115. Across 20 sets of permuted training labels, mean AP across seeds had median 0.086 and a descriptive 5th–95th percentile range of 0.079–0.096. In 4 of 20 repeats, the shuffled-label baseline matched or exceeded residual AP.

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
