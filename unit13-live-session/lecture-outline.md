# Lecture: AI for Real-World Clinicogenomic Data

**Length:** 30 min lecture + 15–30 min demo
**Audience:** Students who have already covered NGS analysis, protein language models, and generative AI approaches in life sciences.

**Central arc:** The sequencing is the easy part. The clinical data is the bottleneck, and AI is what unlocks it.

---

## Lecture outline (30 min)

### 1. Hook (3 min)
- Pose a question a trial can't answer, e.g. "How do patients with a rare co-mutation do on drug X in routine care?"
- Define real-world data (RWD) vs. trial data.
- Define the clinicogenomic record: NGS report + EHR + outcomes.

### 2. Where the data comes from (5 min)
- Sources: EHRs, claims, registries, testing labs.
- Panels vs. exome/genome; why real-world NGS is patchier than what students saw in the NGS unit.
- Real-world endpoints (e.g. rwPFS) vs. trial endpoints.
- *Trim this section first if time runs short.*

### 3. AI job one: structuring (6 min)
- Progression: rules → NLP → LLM extraction from notes and reports (ties to gen AI unit).
- Core idea: the LLM reads free text and fills a fixed schema, so each report becomes a row in a table that can be joined to genomic data by patient ID.
- The schema is a design choice: which fields exist, and how "not mentioned" differs from "negative."
- Validation: precision/recall/F1 against human abstraction.
- Case study: MSK-CHORD (24,950 patients; NLP annotations + medication, registry, demographic, and tumour genomic data).

### 4. AI job two: learning from linked data (7 min)
- Outcome prediction. Key result: in MSK-CHORD, survival models that added NLP-derived features (e.g. sites of disease) outperformed models using genomics or stage alone.
- Protein language models for variants of uncertain significance, with RWD as a check on predictions (ties to PLM unit).
- Multimodal foundation models and digital twins.
- Industry example: Tempus (testing business generates the data; data licensing and AI models sit on top).

### 5. What goes wrong (5 min)
- Selection bias (who gets sequenced, and when) and confounding.
- Extraction errors become label noise: wrong data that looks clean.
- Ancestry gaps in cohorts.
- Privacy and data-use restrictions.
- Commercial data access.
- Reality check: on the CORAL benchmark of real oncology progress notes, GPT-4 reached an exact-match F1 of only 0.51.

### 6. Wrap and discussion (4 min)
- One-line takeaway: AI turns clinical text into analyzable data, but the biases of observational data remain.
- Discussion question: "Would you trust an external control arm built this way for a drug approval?"

---

## Demo plan (15–30 min)

Mirrors lecture sections 3 and 4. Uses TCGA-Reports: real pathology reports, openly downloadable, linked to TCGA genomics by patient ID.

### Part 1: LLM extraction (10 min)
- Pick a few TCGA pathology reports.
- Prompt an LLM live to return JSON: histology, grade, stage, margin status, lymph node counts, biomarker results.
- Compare the output with TCGA's curated clinical fields (stage, histology) for the same patient; compute precision and recall on screen.
- Choose at least one report with a trap (negation, missing value, ambiguous staging) to show label noise.

### Part 2: Linked analysis in cBioPortal (10–15 min)
- Open the same patient or cohort in cBioPortal; show mutations and survival.
- Build a cohort live (e.g. lung adenocarcinoma, KRAS G12C), plot survival, split by a co-mutation such as STK11.
- Optionally switch to the MSK-CHORD study and split by an NLP-derived field such as site of metastasis.
- Ask the class why the curves might mislead: who got sequenced, when, and how sick they were.

### Part 3 (optional): notebook (5 min)
- Fit a survival model on genomics alone, then add extracted/NLP-derived features; compare concordance index.
- Pre-run; walk through output only.

### 15-minute version
Part 1 plus one survival plot from Part 2.

### Prep checklist
- [ ] Download TCGA-Reports and select demo reports.
- [ ] Draft extraction schema and prompt.
- [ ] Pull matching TCGA clinical fields as the answer key.
- [ ] Dry-run the cBioPortal clicks (study names and field names change); confirm MSK-CHORD is available there.
- [ ] Save screenshots as a fallback.

---

## Caveats to state in class
- TCGA is a research cohort, not true RWD, though its pathology reports were written during routine care.
- Pathology reports are not oncologist progress notes; progress notes are harder.
- Real notes (CORAL, MIMIC) need PhysioNet credentialing; the license bars sharing access, and MIMIC data may not be sent to third-party LLM APIs without zero-retention guarantees.

---

## Resources
- TCGA-Reports dataset (9,523 reports, 32 cancer types): https://data.mendeley.com/datasets/hyg5xkznpx/1
- TCGA-Reports code: https://github.com/tatonetti-lab/tcga-path-reports
- TCGA-Reports paper (Kefeli & Tatonetti, Patterns 2024): https://pmc.ncbi.nlm.nih.gov/articles/PMC10935496
- MSK-CHORD paper (Nature 2024): https://pubmed.ncbi.nlm.nih.gov/39506116/
- CORAL dataset (credentialed): https://physionet.org/content/curated-oncology-reports/1.0/
- CORAL paper: https://arxiv.org/abs/2308.03853
- PhysioNet policy on LLM use: https://physionet.org/news/post/llm-responsible-use/
- Agentic LLM extraction from oncology notes (F1 0.93): https://arxiv.org/pdf/2512.19864v1
- NASEM workshop, AI in Genomics and Precision Health (2026): https://nationalacademies.org/read/29392/chapter/1