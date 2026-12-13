# LogXY report writing standards

These standards govern the Final Technical Research Report, Official PoliTO Internship Report and Executive Summary. Match depth and front matter to the audience. The [handover sequence](MASTER_RESEARCH_ROADMAP_2026-12-10.md#handover-sequence) sets flexible length targets. Verify institutional requirements before finalizing the internship submission.

### Language and presentation

- Professional academic English.
- LaTeX-based document preparation.
- Consistent scientific terminology.
- Descriptive model and method names.
- No unnecessary experiment dates or daily chronological narration in final reports.
- No automatically generated date on the title page unless institutionally required.
- Preserve publication years in academic references.
- Keep experiment dates, run identifiers and detailed provenance in technical records and appendices where necessary.
- Do not include conversational development logs.
- Follow applicable academic disclosure requirements.
- Do not use unsupported claims or fabricated scientific explanations.

### References and bibliography

- IEEE-style numbered citations such as [1], [2] and [3].
- Clickable in-text citations.
- Clickable DOI and official source links.
- Complete shared `references.bib`.
- Verified bibliographic metadata.
- References for all relevant papers studied, implemented or adapted.
- References for unsuccessful research methods where relevant.
- Official dataset citations.
- Relevant technical documentation.
- Relevant open-source repository references.
- Every bibliography entry should have an identifiable role in the research.
- No fabricated authors, titles, DOI values or URLs.

### Tables, charts and technical illustrations

Choose illustrations and tables that answer the research question.

- Benchmark comparison tables.
- Ablation tables.
- Dataset statistics tables.
- Model architecture comparisons.
- Bar charts.
- Line charts.
- Precision–recall curves.
- FROC curves.
- Recall versus false-positive plots.
- Scatter plots.
- Heatmaps.
- Visibility maps.
- Detection visualizations.
- Segmentation visualizations.
- Failure-case visualizations.
- Occlusion illustrations.
- Camera geometry diagrams.
- Multi-view geometry diagrams.
- RGB–thermal fusion diagrams.
- Drone swarm diagrams.
- Tracking visualizations.
- Final system architecture diagrams.
- Mathematical equations.
- Algorithm pseudocode.

Apply these checks to every figure and table.

- Have a descriptive caption.
- Be numbered.
- Be referenced from the surrounding text.
- Identify the dataset and evaluation protocol where relevant.
- Clearly distinguish real from synthetic evidence.
- Use verified source data.
- Use consistent typography, units, labels and decimal precision.
- Avoid misleading comparisons across incompatible benchmarks.

Do not fabricate missing precision–recall curves or FROC curves.

### LaTeX technical standards

Select compatible packages from the following list.

- `biblatex` with IEEE-style bibliography, or a compatible IEEE bibliography solution.
- `hyperref`.
- `cleveref`.
- `booktabs`.
- `longtable`.
- `tabularx`.
- `siunitx`.
- `amsmath`.
- `amssymb`.
- `graphicx`.
- `subcaption`.
- `pgfplots`.
- `tikz`.
- `algorithm` and `algpseudocode` where appropriate.
- `microtype`.
- `glossaries` or an equivalent abbreviation system.

Choose a compatible and reproducible package configuration.

Include the following elements where appropriate.

- Professional title page.
- Abstract.
- Table of Contents.
- List of Figures.
- List of Tables.
- List of Abbreviations.
- Numbered sections.
- Numbered equations.
- Appendices.
- Bibliography.
- Reproducible compilation instructions.

Use a restrained academic color palette, white page backgrounds, consistent typography and vector graphics where practical.

### Scientific standards

- Include successful and unsuccessful experiments.
- Distinguish measured results from interpretations.
- Distinguish implemented methods from literature-only investigations.
- Distinguish architectural contributions from additional modalities and training.
- Preserve exact evaluation metric definitions.
- Report actual operating-point false positives separately from FROC.
- Report sample size and uncertainty where relevant.
- Explicitly document calibration and generalization limitations.
- Do not claim universal superiority over YOLO.
- Do not claim real drone swarm or native-camera validation.
- Do not claim operational readiness without supporting evidence.

### Reproducibility review

Record the TeX engine, package versions, bibliography backend and clean build command. Review the build log, broken links, unresolved citations and layout warnings. For each numerical claim retain a source file, row, protocol, denominator, calibration lineage and uncertainty estimate where available. Mark unavailable quantities explicitly. Ask a reader to trace each headline conclusion to its table and source data.
