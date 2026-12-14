# LaTeX production plan

This is a directory specification for later stages. No report source or report PDF is created here.

```text
docs/literature/references.bib                 canonical, shared by all targets
docs/report_preparation/                      immutable numerical and provenance inputs
reports/
  shared/
    logxy.sty                                 typography and packages
    notation.tex                              variables from M inventory
    abbreviations.tex                         approved terminology
    tables/                                   verified numeric extracts
    figures/                                  cleared vector or raster copies only
  technical/                                  main.tex, chapters/, appendices/
  polito/                                     main.tex, sections/, university class
  executive/                                  main.tex, sections/
  build/                                      ignored, one output directory per target
```

Follow [the permanent standards](../planning/REPORT_WRITING_STANDARDS.md). Use academic English, white pages, dark text and restrained blue accents. Use descriptive method names. Suppress automatic dates with `\date{}` unless an institutional template requires a date. Keep publication years. Omit development chronology from the narrative.

Use the validated Unicode Tectonic 0.17.0 and IEEEtran.bst 1.14 configuration in [the fixture](../literature/citation_test.tex). Resolve the bibliography as `../../docs/literature/references` from each target. Include only cited keys. Use fontspec, microtype, geometry where permitted, amsmath, amssymb, graphicx, booktabs, longtable, tabularx, siunitx, subcaption, algorithm, algpseudocode, xurl, hyperref then cleveref. Prefer a simple abbreviation table or configure a separate glossary pass if required. Use PDF vectors from checked SVGs or lossless PNG for rasters. Verify embedded fonts and color-blind legibility.

Plan title, abstract, contents, lists of figures, tables and abbreviations, notation where useful, numbered chapters, appendices and references for long documents. Confirm the university format separately. Keep the executive layout proportionate. Use labels for equations, figures, algorithms and tables. Present fractions and FP rates to three decimals by default, show more digits for near ties, decimal points for SI values and percentage-point deltas with units. Never test the budget against rounded numbers.

## Validation sequence

1. From repository root run `python docs/report_preparation/build.py` and `python docs/literature/validate.py --compile`. The latter builds the bibliography fixture alone.
2. In a future authorized writing stage, pin the TeX bundle, record engine and package versions, use a fresh per-target build directory and verify rights for every asset. From a completed target directory the planned command is `tectonic --keep-logs --keep-intermediates --outdir ../build/technical main.tex`, substituting the appropriate target. Confirm the template and relative input paths first.
3. Inspect the final log for missing fonts, overfull lines, unresolved citations and cross-references. Test clickable numbers, DOI links and official URLs. Check lists, page breaks and numbering by rendering pages. Reconcile numerical tables with source rows and units. Review sensitive pixels, private paths, PDF metadata and permissions before any distribution.
