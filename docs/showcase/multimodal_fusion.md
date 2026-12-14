# Fusion order changes the answer

![Registered RGB and thermal evidence with post-consensus refinement](../../assets/showcase/animations/fusion.gif)

The O3 example combines a registered RGB integral with thermal predictions. Cyan boxes are RGB predictions, green is ground truth, red is thermal consensus and gold is a coordinate adjustment with thermal confidence retained. Gold illustrates the archived post-consensus variant. Individual boxes cannot establish a gain.

![Recall, localization and false alarms](../../assets/showcase/fusion/tradeoffs.svg)

[PNG version](../../assets/showcase/fusion/tradeoffs.png)

## Matched scene checks

| Scene | Thermal consensus | With RGB | Interpretation |
|---|---|---|---|
| O5 | R25 85% | WBF 95% | Additional coverage |
| O3 | R50 81.82% | Refine first 95.45% | Better localization |
| O3 | R50 81.82% | Refine after 77.27% | Adjustment can hurt |
| O2 | R25 100% | Refine first 92% | Lost detections |

[Scene-level rows](../benchmarks/mr28_multiview_multimodal_20261213/mr28_scene_breakdown.csv) support these comparisons. The archived figure does not identify individual rescue-only hits. The recall route starts with thermal consensus and accepts supplemental RGB evidence. WBF allows alignment error. The localization route uses per-view RGB boxes before projection and consensus. If registration fails, prefer thermal geometry alone.

[Showcase index](README.md) · [Project overview](../../README.md) · [Credits](ASSET_ATTRIBUTION.md)
