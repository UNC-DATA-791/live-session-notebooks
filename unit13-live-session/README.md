# Unit 13 live session

AI for real-world clinicogenomic data. A short lecture (30 minutes at most) on
how language models turn clinical notes into data, and what that data can and
cannot tell us. The main example is MSK-CHORD
([Jee et al. 2024](https://www.nature.com/articles/s41586-024-08167-5)).

The notebook ends with a demo that turns a made-up clinical note into a table
row with Claude. It needs an Anthropic API key, typed into the password box in
the notebook. Do not paste real patient data. No GPU is needed.

| Notebook | Open in molab |
| --- | --- |
| Live session | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/UNC-DATA-791/live-session-notebooks/blob/main/unit13-live-session/live-session.py) |

## cBioPortal demo

Does STK11 status matter for survival in KRAS G12C lung adenocarcinoma?

1. Open [MSK-CHORD in cBioPortal](https://www.cbioportal.org/study/summary?id=msk_chord_2024)
   and tick **Lung Adenocarcinoma** under Cancer Type Detailed (5,957 patients).
2. Query `KRAS: MUT = G12C`. On the **Download** tab, copy **Altered samples**.
3. Back on the study page, click **Clear All Filters**, then paste the list into
   **Custom Selection** (793 patients).
4. Query `STK11: MUT`, then open **Comparison/Survival** and **Survival**.

| Group | Patients | Median overall survival (months) |
| --- | --- | --- |
| STK11 mutated | 201 | 21.7 |
| STK11 not mutated | 592 | 50.3 |

These curves are unadjusted real-world data from one center. They show an
association, not a cause, and not how well a KRAS drug works.

`lecture-outline.md` holds the planning outline.
