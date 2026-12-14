# LogXY bibliography

Use [references.bib](references.bib) as the shared citation file for both future reports. [Audit findings](bibliography_audit_report.md) describe the evidence and its limits. The [minimal document](citation_test.tex) is a validation fixture. Keep its Unicode font setup, xurl, hyperref and IEEEtran BibTeX backend. Cite stable keys with `\cite{dinov3}` and remove the fixture's wildcard in eventual reports. Cite a release alongside its paper when the data version matters. A repository citation alone cannot establish performance.

## Review and maintenance

1. Edit [reviewed metadata](literature_inventory.csv) in UTF-8. Match DOI, arXiv and title before adding a key. Prefer the published work and retain the preprint identifier. Keep distinct software and data releases separate. Leave dates blank when the source has no reliable year. Record verification in [source checks](literature_verification.csv). Keep private files and local paths out of Git.
2. Update the [usage](literature_usage_mapping.csv), [experiment](literature_experiment_mapping.csv) and [proposed section](literature_report_section_mapping.csv) rows. Update [datasets](dataset_reference_inventory.csv), [software](software_technical_references.csv), [recommendations](supervisor_reference_inventory.csv), [attribution](scientific_attribution_audit.csv), [aliases](duplicate_reference_audit.csv) and [open questions](missing_unverified_references.csv) when relevant. Recheck the audit narrative.
3. From the repository root run the following with Python 3.11 or newer. Use standard Python with assertions enabled. Only use the rebuild flag after reviewing metadata edits. It regenerates the canonical bibliography and summary. The ordinary check and portable tests require no network or private files.

```sh
python docs/literature/validate.py --rebuild
python docs/literature/validate.py
python -m pytest -q tests/test_bibliography.py
python docs/literature/validate.py --compile
python docs/literature/figures.py /tmp/logxy-literature
```

Compilation additionally needs Tectonic (tested with 0.17.0), its TeX bundle including IEEEtran.bst 1.14, and PyMuPDF. The initial TeX bundle fetch may need network access. The temporary PDF is checked for resolved citation numbers, internal targets and exact URI coverage. This check does not contact remote servers. Matplotlib generates SVG and PNG figures locally. Review changes to the CSVs, BibTeX and [summary](bibliography_summary.json) together. The checked CSVs preserve human judgments. Rebuilding does not repeat external searches or recover private correspondence.
