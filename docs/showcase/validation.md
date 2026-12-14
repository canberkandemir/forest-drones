# Showcase validation

## Scope and evidence

The [inventory](asset_manifest.csv) covers 48 public files, 6,861,705 bytes in total. The 11 benchmark graphics and seven diagrams have both SVG and PNG versions. Four JPEG panels, six three-frame GIFs, one PNG film preview and one H.264 MP4 complete the set. FFmpeg decoded 720 frames in 72 seconds at 1280 × 720. The largest asset is 1,277,201 bytes. Two researcher-only GIFs are excluded from public totals.

The [offline checks](../../tests/test_showcase.py) reconstruct the five main comparisons, validate the thermal labels, compare generated SVGs, check local links and section anchors, inspect media and verify the profile links, routes and command options. The summary table restates the dataset-specific results with separate units. [Benchmark notes](benchmark_results.md) identify the source protocols. The legacy selective row was checked against its external frozen summary, outside the normalized table. Matching scores do not recover the six absent rescue cutoffs.

The [workbook verifier](../report_preparation/verify_local.py) confirmed the original digest, 116 sheets and all 53 shortlisted figure hashes and dimensions. No new detector outputs, threshold searches, tracking runs or TEST evaluations were used. Research commands were checked statically only.

## Regression

The full offline suite passed 852 tests with three skips and three warnings, including seven showcase checks. The lightweight CI workflow includes the showcase module. The roadmap test checks handover numbering and dependencies in Markdown and CSV.

## Display and rights

GitHub's Markdown API returned seven tables and nine inline images. Local Chrome previews of that HTML at 390 and 1,024 pixels in light and dark themes loaded every image without page-level horizontal overflow. Wide tables scroll inside their own region. Open the vector or PNG links for small labels on phones. The live GitHub repository was also inspected in Chrome at 390 pixels in dark mode and 1,280 pixels in light mode. Both loaded all nine exhibits and seven tables, with document width equal to viewport width. The direct video link returned HTTP 200 as a file download.

All selected reference links are drawn from the [canonical inventory](../literature/literature_inventory.csv). The Science Robotics publisher blocked automated access. Crossref confirmed the DOI and exact title. Two IEEE redirects returned HTTP 202. Bibliographic identity does not guarantee open full text.

Public derivatives were visually inspected against the [source review](ASSET_ATTRIBUTION.md). Only CC BY 4.0 AOS frames, project-generated simulator outputs and aggregate exhibits are included. Public ForestPersons and ForestPersonsIR animations are chart sequences. Archived photos and model panels stay local. No archival frame demonstrated an individually attributable RGB rescue hit, so the [matched scene comparisons](multimodal_fusion.md) document gains and losses.

[Showcase index](README.md)
