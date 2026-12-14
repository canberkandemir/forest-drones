# Stage 10.1 · Literature and bibliography audit

**14 December 2026 · Accessible-source audit complete.** The next step requires researcher review. The [open questions](missing_unverified_references.csv) remain part of the release.

## Coverage and confidence

The audit started at `fe5006d`. The search covered project instructions, planning and report standards, 217 registry rows, 224 report Markdown files, the MR-13 inventories, final selection, source and configuration files, historical references, presentation text, research notes and Git messages. Text extraction and identifier searches supported targeted inspection. They do not prove that every mention was found. Private documents stay local.

Davide Baroli's original *Finding People Under Dense Vegetation with DINOv3* proposal was recovered and inspected. It frames label-efficient person detection under occlusion, anomaly scoring, web and satellite features, thermal and multi-view integration, and historical feasibility questions. The six core citation groups map to dinov3, weitefeld, forestPersons, sarAOS and autonomousSAR, nomad, and wisard. The named comparisons and dataset table also inform the [recommendation inventory](supervisor_reference_inventory.csv). It contains **28** records linked to named works, resources or method families and **9** associated records without direct recommendation evidence. Counts include separate release and paper records. They do not count messages or imply Davide sent each URL.

Gmail required reauthentication. No WhatsApp archive was connected. Meeting notes support the nnU-Net direction and project records support ForestBelongings and MALA. The exact decoder and camera links shared in meetings remain uncertain. Request only relevant excerpts, original links or slides, particularly for SARD (2021), the detector variant and weekend example. The two 2020 SARD records do not settle the 2021 citation.

| Source class | Records | Interpretation |
|---|---:|---|
| Academic | 131 | 50 journal articles, 67 proceedings entries, one book and 13 arXiv-only records |
| Dataset | 43 | 40 linked to a related work or context, three without a confirmed publication link |
| Software and technical | 51 | Repositories, model cards, documentation and camera resources |
| Total | 225 | 192 historical associations and 33 supplementary sources |

Academic metadata supports **117 journal or proceedings records**. This count does not certify individual review processes. Of the 131 academic records, ten have local PDF text evidence and 121 are conservatively classified as bibliographic evidence only. No full reading is implied. Two manufacturer PDFs were checked separately. Verification used publisher and proceedings records, Crossref, DataCite, arXiv, project sites and local copies. Some direct OpenReview requests were blocked. For those works, proceedings indexes, author records or local PDFs supplement preprint metadata. The [verification table](literature_verification.csv) records evidence and access per key. A missing DOI means none verified, including 27 academic records and 71 other resources. The 67 undated records are nonacademic. The 11 open cases include correspondence, provenance and access issues, some overlapping verified records. They cannot be added to 225 as missing publications.

## Identity and version decisions

- Consolidated 69 publication and preprint pairs under shared keys. Count each pair once. Retained matching paper and deposit titles as separate entities. The [alias audit](duplicate_reference_audit.csv) also records two rejected DOI candidates and two retained versions.
- The [TMLR announcement](https://groups.google.com/g/tmlr-announce-weekly/c/OZTHDqsEr_c) supports the 2026 DINOv3 record alongside its 2025 preprint. The [MICCAI author list](https://papers.miccai.org/miccai-2026/0281-Paper0995.html) supports six authors for Dino U-Net. The conference year is 2026 and the Springer volume carries 2027.
- The [JKU index](https://github.com/JKU-ICG/AOS/tree/stable_release/AOS%20Data) associates reciprocal visibility with an image-fusion deposit. [First](https://doi.org/10.5281/zenodo.10210035) and [later](https://doi.org/10.5281/zenodo.10450971) records share a concept. Neither verifies a reciprocal-visibility dataset. Use the [published paper DOI](https://doi.org/10.1109/LGRS.2024.3451486). Keep the [official swarm dataset](https://doi.org/10.5281/zenodo.7472380) distinct from local simulations.
- The [Bimber screen](../research/bimber_publication_screening.csv) covered 205 records. Retain the 29 A–C records and 14 D background records. The remaining 162 are outside scope. Match the historical matrix by title and identifier because BIM numbers differ between tables. The local AOS data paper concerns nesting observation. It cannot establish the SARAOS raw release.
- The 33,000-scene resource, Semantic Drone and Imagenette have no confirmed publication link here. Dataset links may describe a related study rather than the precise release. Distinguish original tracking data from VTUAV-det and a HERIDAL mirror from its original university host. Keep internal simulation, motion and camera perturbation results in their project reports.

## Use and attribution

One direct implementation and 25 adaptations account for **26** method references. Seven baseline references are counted separately. Of 32 investigation-only records, 29 are unimplemented and three explicitly rejected. Eleven sources overlap unsuccessful or inconclusive work. These flags describe project results, not judgments of the cited papers. A historical association may be established by a named method or dataset. It does not imply the original authors' code was run. Supplementary citations supply later context.

The [291 preliminary links](literature_experiment_mapping.csv) use the MR-13 registry snapshot, project phase names and two review contexts. A code path identifies relevant project work. The relationship column determines whether it is implementation evidence. The consolidation report and E-number locate historical records when a direct report or benchmark path was unavailable. Empty implementation fields preserve evidence gaps. Section assignments are proposals only.

The [17 attribution decisions](scientific_attribution_audit.csv) separate medical DINO-MVR, FCOS, LoRA and decoder precedents from local readout, pseudo-mask and localization choices. Exact FP32 maps, geometric consensus, conditional slicing, thermal rescue, alignment tolerance, synchronization comparisons and visibility diagnostics are project engineering choices. Kalman filtering and ByteTrack motivate only parts of tracking. Rate coding, DTSS and deferred one-step conversion have distinct statuses. No novelty or deployment claim follows from these mappings.

## Topic coverage

Each record has one primary topic, including associated software and datasets.

| Topic | Academic | Dataset | Technical | Total |
|---|---:|---:|---:|---:|
| Airborne optical sectioning | 26 | 16 | 6 | 48 |
| Forest and aerial datasets | 14 | 18 | 1 | 33 |
| Object detection | 16 | 0 | 13 | 29 |
| Segmentation and decoders | 9 | 2 | 3 | 14 |
| Light-field background | 14 | 0 | 0 | 14 |
| Localization and confidence | 12 | 0 | 1 | 13 |
| Vision foundations | 5 | 0 | 7 | 12 |
| Historical optimization | 5 | 0 | 4 | 9 |
| Multimodal fusion | 5 | 3 | 0 | 8 |
| Multi-view geometry | 4 | 0 | 3 | 7 |
| Transfer learning | 5 | 0 | 1 | 6 |
| Temporal tracking | 4 | 1 | 1 | 6 |
| Drone swarms | 4 | 2 | 0 | 6 |
| Small objects | 3 | 0 | 1 | 4 |
| Software and tracking | 0 | 0 | 4 | 4 |
| World models | 1 | 0 | 2 | 3 |
| Anomaly detection | 3 | 0 | 0 | 3 |
| Evaluation protocols | 1 | 1 | 1 | 3 |
| Camera compatibility | 0 | 0 | 3 | 3 |

## Release checks

The [reproduction procedure](README.md) regenerates the shared BibTeX file and summary from reviewed CSVs. The 17-page IEEE test resolved all 225 keys, all distinct URI targets and three internal citation destinations. The local suite passed 837 tests with three skips and three warnings. The two charts remain local. The 116-sheet workbook retained SHA-256 `0d78e120d85d476e6bdfc00622d0a6f38f2763ab0bdbe074ba747318acb2dc1b`. This documentation audit required no experiment tracking run. No model evaluation, protected split access, report drafting or subsequent stage was undertaken.
