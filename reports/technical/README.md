# Technical report build and audit

Stage 10.4 is complete for internal researcher review. The [build record](summary.json) describes the delivered PDF. The report, manuscript, figures derived from local research and source archive remain outside Git. No public release is authorized. The project README continues to point to the approved showcase only.

## Compile the supplied internal project

Use Tectonic 0.17.0 with its XeTeX engine and the supplied LaTeX directory. Run Tectonic twice to stabilize the table of contents. Its first build needs the TeX support bundle. The prepared files contain all rendered exhibits and the generated numbered bibliography. No detector environment, credentials, data download or Biber process is required.

    cd "$REPORT_SOURCE"
    tectonic --keep-logs --keep-intermediates main.tex
    tectonic --keep-logs --keep-intermediates main.tex
    python tools/validate.py .

Validation requires PyMuPDF. Keep the output directory private. The standalone command writes main.pdf and the machine-readable summary. Recompilation can change PDF metadata and byte hashes. Compare the document, citation keys, counts and source digests as well as recording the new digest.

## Validate the second edition

The revised archive builds directly with the commands above. Keep the original edition as an independent backup. Run the internal tools/draw.py with a fresh destination directory to regenerate 36 vector exhibits from the frozen diagram and chart inputs. Exhibit hashes bind the supplied files to the source copy. A visual match alone need not imply identical PDF metadata.

The revised 118-page edition adds 17 implementation diagrams, 15 benchmark charts and seven tables. Four older charts were redrawn. Each of the 118 pages matched the independently compiled ZIP in extracted text and rendered pixels at 72 dpi. The trajectory figure intentionally uses a clipped portion of an archived composite. The validator checks the effective PDF clipping rectangle and the visible panel dimensions.

The [original conversion table](../../docs/reports/dinov3_mvr_ann2snn_val600_2026-10-22.md) distinguishes AP50 from recall. The first edition mislabeled the ANN and four-step values 0.8162 and 0.7622 as recall. They are AP50. The respective recalls are 0.8077 and 0.7156. The revision covers all four settings and keeps the later holdout experiment separate. Historical measurements are unchanged.

## Regenerate first-edition inputs only

The following procedure belongs to the first edition. Running prepare.py in the revised project would replace its edited assets and manifests. Use the supplied revision archive for the current edition.

Use a fresh external copy of the complete supplied manuscript. REPORT_SOURCE must be its absolute path. LOGXY_ROOT is the authorized external archive root containing outputs. From the repository root in an isolated Python environment run

    python -m pip install -r reports/technical/requirements.txt
    python reports/technical/prepare.py "$REPORT_SOURCE" "$LOGXY_ROOT"
    python reports/technical/bibliography.py "$REPORT_SOURCE"
    cd "$REPORT_SOURCE"
    tectonic --keep-logs --keep-intermediates main.tex
    tectonic --keep-logs --keep-intermediates main.tex
    python tools/validate.py .

The generator reads the [evidence index](../../docs/report_preparation/README.md), selection manifests, [approved derivatives](../../docs/showcase/ASSET_ATTRIBUTION.md) and four archived synthetic figures from the paired forest and swarm simulator outputs. It writes over generated inputs in the copy. It checks every nonempty metric field and the digest of each primary source. The selection, method descriptions and derived tables remain tied to this research snapshot. Review narrative numbers and supplementary comparisons independently after any source change.

Pybtex parses [the shared bibliography](../../docs/literature/references.bib). The formatter numbers cited entries by first appearance and produces a LaTeX bibliography with IEEE-style author initials and clickable DOI or source links. The 225 records remain in the canonical source. The first edition cites 96 records. The revision retains those and adds 17, including the remaining sources mapped to supervisor objectives. Keep author order, preserve accents and omit dates absent from official records.

## Validation boundaries

The build resolves 48 equations, 15 algorithms, 59 figures and 39 tables. Numerical checks cover the 49 selected source records. The external claim manifest associates the 25 supported statements with their data, protocol, fields and limitations. The companion files cover additional comparisons and the 26 evidence gaps. Neither the manuscript nor the build authorizes protected-partition access. Keep the missing historical thresholds and the limited transfer evidence explicit.

The delivered PDF was rendered page by page and inspected, including the opening matter, geometry, detector tables, simulator plots, bibliography and appendices. The build contained no unresolved citations, missing references, font substitution errors or overfull boxes. The second report requires researcher review of this document first.
