# Technical report blueprint

**Detection of People Under Dense Vegetation from Aerial Imagery Using DINOv3, Geometric Multi-View and RGB–Thermal Fusion**

Audience — LogXY and Davide Baroli. Thematic planning only. Page allocations are approximate. Each pair of subsections shares the chapter question, source list, evidence restrictions and dependencies. The first sets out the design and definitions, the second tests the interpretation. Use chapter-level page estimates flexibly, roughly 40% for setup and 60% for appraisal. No duplicate results. Reuse earlier table numbers in synthesis.

Each E number points to one registry owner. Consult experiment_to_report_mapping.csv for placement. C identifies exact source rows and restrictions, N negative evidence, M notation, A algorithms, T tables, V figures, H charts and G open cases. A dash means no dedicated item. Review access before selecting citations.

## 1. Abstract · ~1 page

Which findings survive the evaluation restrictions?  Dependencies — Write last after 23–27.

### 1.1 Scope and denominators

Candidate citations — dinov3

Methods — —

Pseudocode — —

### 1.2 Principal trade-offs and limits

Registry — Cross-reference only

Evidence — C01 C06 C09 C16

Exhibits — Cross-reference only

Negative findings and limits — Carry forward the cited evidence restrictions.

## 2. Objectives · ~2 pages

Which original objectives received evidence?  Dependencies — Proposal and supervisor inventory.

### 2.1 Proposal and later recommendations

Candidate citations — dinov3 forestPersons

Methods — —

Pseudocode — —

### 2.2 Fulfillment and deferrals

Registry — Cross-reference only

Evidence — O01–O25

Exhibits — T39

Negative findings and limits — G01, G02, G03

## 3. Related work · ~5 pages

Which ideas came from prior research?  Dependencies — 2.

### 3.1 Representation and detector lineage

Candidate citations — dinov3 dinoMVR sarAOS

Methods — —

Pseudocode — —

### 3.2 Aperture and thermal precedents

Registry — E218

Evidence — literature_to_evidence_mapping.csv

Exhibits — T40

Negative findings and limits — G12

## 4. Datasets and analysis · ~5 pages

Which annotations support each comparison?  Dependencies — 2–3.

### 4.1 Access, pose, belongings and visibility

Candidate citations — forestPersons belongings wisard

Methods — —

Pseudocode — —

### 4.2 Split integrity and registration

Registry — E004 E016 E026 E027 E028 E029 E097 E126 E155 E159 E162 E170 E181 E182 E183 E184 E185 E186 E190 E195

Evidence — E026 E186

Exhibits — T27 V01, V13, V52 H11

Negative findings and limits — N082, N090, N093, N094, N097 G04, G05, G06, G16, G17

## 5. Experimental protocols · ~5 pages

How were operating points fixed?  Dependencies — 4.

### 5.1 Calibration, ranking and matching

Candidate citations — coco calibration

Methods — M11, M41, M42, M43, M44, M48

Pseudocode — —

### 5.2 Uncertainty and exposure

Registry — E025 E153 E202 E207 E208

Evidence — C01 C06

Exhibits — T29, T30 V50

Negative findings and limits — G13

## 6. Foundation models and heads · ~5 pages

Which representations support detection?  Dependencies — 3–5.

### 6.1 Frozen features and FCOS assignment

Candidate citations — dinov3 dinoMVR fcos fpn

Methods — M01, M02, M03, M04, M06, M07, M08, M09, M10

Pseudocode — —

### 6.2 Readout capacity and sharing

Registry — E023 E037 E038 E039 E040 E041 E042 E043 E044 E052 E053 E055 E056 E058 E059 E060 E064 E067 E080 E098 E122 E123 E132 E133 E134 E139 E148

Evidence — E040 E064 E098

Exhibits — T28

Negative findings and limits — N005, N029, N031, N032, N033, N043, N058, N059, N065, N066, N067, N070, N075 G11

## 7. RGB detection · ~4 pages

Which single-frame RGB baseline performed best?  Dependencies — 4–6.

### 7.1 Pretraining and supervised baselines

Candidate citations — yolo11 fcos

Methods — —

Pseudocode — A01

### 7.2 Selective rescue and false alarms

Registry — E030 E031 E032 E033 E034 E061 E066 E068 E070 E071 E107 E117 E125 E149 E189 E192

Evidence — C01

Exhibits — T01 V20, V21, V49 H01, H02

Negative findings and limits — N002, N026, N027, N050, N060, N076 G15

- C01 · Conventional RGB — Image-disjoint, source folders exposed. Recipes differ.

## 8. Thermal detection · ~4 pages

How does adaptation change recall and false alarms?  Dependencies — 4–6.

### 8.1 Zero-shot and adapted heads

Candidate citations — forestIR lora yolo11

Methods — —

Pseudocode — A02

### 8.2 Thermal scaling and YOLO controls

Registry — E154 E156 E157 E174 E175 E193 E198 E204

Evidence — C03, C04

Exhibits — T03, T04 V51

Negative findings and limits — N079, N080, N098 G22

- C03 · Thermal adaptation at 1000 — Validation only. Keep the actual FP50 separate from FP25.

- C04 · Thermal adaptation at 3000 — No independent confirmation of the selected configuration.

## 9. Adaptation · ~4 pages

How sensitive are results to label budget and initialization?  Dependencies — 6–8.

### 9.1 LoRA, nesting and satellite weights

Candidate citations — lora hfSat randomErasing

Methods — M05

Pseudocode — —

### 9.2 Augmentation and interrupted controls

Registry — E046 E047 E048 E049 E050 E051 E081 E082 E085 E087 E088 E089 E118 E124 E187 E188 E199 E200 E201 E206 E209

Evidence — E081 E188 C02

Exhibits — T02, T31

Negative findings and limits — N030, N038, N040, N041, N042, N055, N095, N099

- C02 · Frozen versus LoRA — Use the paired interval before discussing reliability.

## 10. Localization and confidence · ~4 pages

Can ranking recover accurate boxes?  Dependencies — 5–9.

### 10.1 Regression, assignment and quality scores

Candidate citations — giou generalizedFocal learnedNms

Methods — M12

Pseudocode — —

### 10.2 NMS, top-k, oracle coverage and calibration

Registry — E054 E057 E069 E083 E099 E100 E101 E102 E103 E104 E105 E106 E115 E116 E119 E120 E121 E165 E177 E178 E179 E210

Evidence — N008 E179

Exhibits — T32 V22, V23 H13

Negative findings and limits — N008, N009, N036, N044, N045, N046, N047, N048, N049, N054, N056, N057, N087 G09, G23

## 11. Decoders and masks · ~4 pages

How does supervision change localization?  Dependencies — 6, 8, 10.

### 11.1 U-Net, pseudo masks and joint heads

Candidate citations — dinoUnet unet nnunet

Methods — M13, M14, M15, M16, M17, M18, M19

Pseudocode — A03, A04

### 11.2 Decoder failures and mask provenance

Registry — E013 E019 E020 E158 E160 E161 E163 E164 E168 E169 E171 E172 E173

Evidence — E169 C05

Exhibits — T05, T33 V18, V19

Negative findings and limits — N006, N081, N083, N084, N085, N086, N088, N089, N091

- C05 · FCOS versus decoder at 400 — Different losses and calibration. Boxes do not establish pixel accuracy.

## 12. Anomaly detection · ~3 pages

Can background scores complement supervised boxes?  Dependencies — 4–5.

### 12.1 RX, patch neighbours and EfficientAD

Candidate citations — rx patchcore efficientAD saai

Methods — M20, M21, M22, M23, M45

Pseudocode — A13

### 12.2 Thermal SAAI and false alarms

Registry — E006 E035 E036 E045 E111 E112 E113 E114 E150 E151

Evidence — C23

Exhibits — T23 V11, V12

Negative findings and limits — N028, N052, N053, N077, N078

- C23 · Continuous thermal anomaly integration — Shared AOS folds. Separate heatmap and box metrics.

## 13. Airborne optical sectioning · ~4 pages

Which observations support refocusing?  Dependencies — 4–5.

### 13.1 Raw, integral and COLMAP evidence

Candidate citations — sarAOS airborneSectioning

Methods — M24, M25

Pseudocode — —

### 13.2 Plane and focus assumptions

Registry — E015 E017 E018 E093 E109 E110

Evidence — E017 E110

Exhibits — T42 V05, V06, V07

Negative findings and limits — N025, N051 G07

## 14. Geometric multi-view fusion · ~5 pages

When do additional views recover people?  Dependencies — 11, 13.

### 14.1 Feature alignment and projected boxes

Candidate citations — multipleView sarAOS

Methods — M26, M27, M28, M30

Pseudocode — A05

### 14.2 Exact FP32 maps and support

Registry — E007 E011 E075 E076 E077 E078 E152

Evidence — C06

Exhibits — T06 V24, V25

Negative findings and limits — N003, N004, N014, N022

- C06 · Single and multi-view thermal — Six positive scenes. Repeated viewpoints and unequal input counts.

## 15. RGB–thermal fusion · ~4 pages

Which paired inputs permit fusion?  Dependencies — 7–8, 13.

### 15.1 Early, feature and decision fusion

Candidate citations — weightedBoxes multispectralFusion

Methods — M31, M32

Pseudocode — —

### 15.2 Alignment errors and asymmetric rescue

Registry — E003 E094 E095 E096 E128 E129 E130 E131 E135 E136 E137 E138 E140 E141 E142 E143 E144 E180

Evidence — C10

Exhibits — T10 V02, V03, V04 H15

Negative findings and limits — N061, N062, N063, N064, N068, N069, N071, N072, N092

- C10 · Paired raw AOS — Same heterogeneous pair. Pooled FROC is not frozen recall.

## 16. Combined fusion · ~5 pages

How does fusion order affect localization?  Dependencies — 14–15.

### 16.1 Thermal priority and weighted boxes

Candidate citations — weightedBoxes multipleView

Methods — M33, M34, M35

Pseudocode — A06, A07, A08

### 16.2 Refinement before geometric consensus

Registry — E002

Evidence — C07, C08, C09, C24

Exhibits — T07, T08, T09, T24 V30, V31, V32, V33 H03, H04

Negative findings and limits — G21

- C07 · Maximum recall — Fold overlap. Point estimate only, no claim of significance.

- C08 · Alignment-tolerant WBF — Intervals compare WBF to thermal only.

- C09 · Maximum localization — No budget-compliance claim. Paired intervals concern LOSO measures only.

- C24 · Joint clustering — Pipeline changes prevent attributing the difference to one operation.

## 17. Temporal methods · ~4 pages

What survives motion and identity association?  Dependencies — 5, 14.

### 17.1 DINO-WM, IAOS and Radon

Candidate citations — dinoWM inverseAOS radon kalman byteTrack

Methods — M36, M39, M40, M46, M47

Pseudocode — A12

### 17.2 Kalman and low-score association

Registry — E009 E010 E022 E191 E211

Evidence — C18

Exhibits — T18 V10, V46, V53 H10

Negative findings and limits — N021

- C18 · Observed tracking — Two synthetic episodes. Input pipelines differ. No tracker-only causal effect.

## 18. Small targets · ~3 pages

When is tiling useful?  Dependencies — 7–8, 14.

### 18.1 Pixel footprint and resolution

Candidate citations — sahi

Methods — —

Pseudocode — A09

### 18.2 Tiled thermal and multimodal costs

Registry — E008 E021 E084

Evidence — C11, C12

Exhibits — T11, T12 V40, V41 H06

Negative findings and limits — N020, N037

- C11 · Conditional slicing — Nine references. Fixed subset, no validated automatic trigger.

- C12 · Thermal slicing cost — Synthetic only. Full frame and tiles have different compute costs.

## 19. Simulation and coverage · ~4 pages

How does canopy obscure the search area?  Dependencies — 13–18.

### 19.1 Ray visibility, scene controls and texture

Candidate citations — reciprocal fieldOfView

Methods — —

Pseudocode — A10

### 19.2 Viewpoint selection and physical blind spots

Registry — E001 E005

Evidence — C13, C14, C15

Exhibits — T13, T14, T15 V14, V15, V16, V17, V34, V35, V36, V37, V38, V39 H05, H12

Negative findings and limits — G25

- C13 · Canopy extremes — Three scenes per condition. No universal occlusion threshold.

- C14 · Low contrast — Simulator temperature contrast only. No sensor guarantee.

- C15 · Physical coverage — Sixteen viewpoints. Clear rays require simulator truth.

## 20. Synchronized acquisition · ~4 pages

How does exposure timing affect moving targets?  Dependencies — 17, 19.

### 20.1 Sequential and synchronized schedules

Candidate citations — swarmStrategy aosSwarm

Methods — M37, M38

Pseudocode — A11, A15

### 20.2 Ghosts, motion and sampling

Registry — E214

Evidence — C16, C17

Exhibits — T16, T17 V42, V43, V44, V45 H09, H14

Negative findings and limits — G19

- C16 · Moving thermal — Six matched simulated worlds, 18 targets, 1.2 m/s. Acquisition duration differs.

- C17 · Moving fusion — Synthetic schedules. Avoid extrapolating a one-target difference.

## 21. Camera compatibility · ~4 pages

Which sensor and geometry assumptions matter?  Dependencies — 13–16, 20.

### 21.1 RGB, monochrome and thermal requirements

Candidate citations — lblastMAP imagingStudio quantumDesign

Methods — M29

Pseudocode — —

### 21.2 Depth, poses, blur, exposure and frame selection

Registry — E014 E215

Evidence — C19, C20, C25, C26

Exhibits — T19, T20, T25 V08, V09, V26, V27, V28, V29 H07, H08

Negative findings and limits — N024 G18

- C19 · Focus depth — Real O6 imagery, software perturbation, five references, nominal FP exceeds target.

- C20 · Localization at nominal geometry — One validation flight. No native L-BLAST trial.

## 22. Cross-dataset transfer · ~3 pages

How much evidence transfers to a new domain?  Dependencies — 4–9.

### 22.1 Weitefeld, SARD, NOMAD and POP

Candidate citations — weitefeld sardData nomad pop

Methods — —

Pseudocode — —

### 22.2 Target adaptation and label mismatch

Registry — E024 E072 E073 E074 E108 E176 E194 E196 E197 E203

Evidence — C21, C22

Exhibits — T21, T22

Negative findings and limits — N096

- C21 · Mountain transfer — Pilot200. No cross-domain ranking versus source data.

- C22 · Integral transfer — Only 18 integral images. Do not pool target domains.

## 23. Consolidated results · ~3 pages

Which contrasts share evaluation conditions?  Dependencies — 5–22.

### 23.1 Matched controls and units

Candidate citations — coco

Methods — —

Pseudocode — —

### 23.2 Ranked versus fixed decisions

Registry — E012 E145 E166 E205 E216

Evidence — C01–C24

Exhibits — T34

Negative findings and limits — N023

## 24. Negative findings · ~4 pages

Which directions failed or stopped?  Dependencies — 6–23.

### 24.1 Controlled regressions and cost

Candidate citations — dtss hybridConversion

Methods — —

Pseudocode — —

### 24.2 Blocked studies, precision and SNN pilots

Registry — E065 E079 E086 E090 E091 E092 E146 E147

Evidence — N002–N099

Exhibits — T35

Negative findings and limits — N007, N010, N011, N012, N013, N015, N016, N017, N018, N019, N035, N039, N073, N074 G08, G10

## 25. Selection and architecture · ~4 pages

Which profiles apply to available inputs?  Dependencies — 23–24.

### 25.1 Candidate criteria and fallback routes

Candidate citations — dinov3 dinoUnet

Methods — —

Pseudocode — A14

### 25.2 Interface, calibration and checkpoint lineage

Registry — E217

Evidence — C01 C04 C07 C09 C16 C25

Exhibits — T36, T37, T38 V47, V48

Negative findings and limits — G24

## 26. Limitations · ~3 pages

Which claims require independent validation?  Dependencies — 4–5, 23–25.

### 26.1 External validity and access

Candidate citations — forestPersons

Methods — —

Pseudocode — —

### 26.2 Selection effects and missing evidence

Registry — E062 E063 E213

Evidence — C26–C28 C27, C28

Exhibits — T26

Negative findings and limits — N034 G20

## 27. Conclusions and future research · ~2 pages

Which remaining questions follow from supported claims?  Dependencies — 25–26.

### 27.1 Bounded synthesis

Candidate citations — dinov3

Methods — —

Pseudocode — —

### 27.2 Independent validation priorities

Registry — Cross-reference only

Evidence — C01 C07 C09 C16

Exhibits — T43

Negative findings and limits — Carry forward the cited evidence restrictions.

## 28. References · ~5 pages

Which sources support the text?  Dependencies — All cited sources.

### 28.1 IEEE key selection

Candidate citations — Only keys cited in the body

Methods — —

Pseudocode — —

### 28.2 Access and link checks

Registry — Cross-reference only

Evidence — references.bib

Exhibits — Cross-reference only

Negative findings and limits — Carry forward the cited evidence restrictions.

## 29. Technical appendices · ~6 pages

How can evidence be reproduced?  Dependencies — Registry and manifests.

### 29.1 Registry, configurations and environment

Candidate citations — Only keys cited in the body

Methods — —

Pseudocode — —

### 29.2 Manifest checks and historical exceptions

Registry — E127 E167 E212

Evidence — benchmark_index.csv

Exhibits — T41

Negative findings and limits — G14, G26
