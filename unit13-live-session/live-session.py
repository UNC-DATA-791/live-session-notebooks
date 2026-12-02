# /// script
# dependencies = [
#     "anthropic==1.8.0",
#     "marimo",
#     "pydantic==2.14.4",
# ]
# requires-python = ">=3.13"
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    from typing import Literal

    import anthropic
    import marimo as mo
    from pydantic import BaseModel, Field

    return BaseModel, Field, Literal, anthropic, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Drug trials data may not apply to many real patients

    **A drug works in a trial. Does it work for *your* patient?**

    - Trials pick patients with care. Many real patients do not get in.
    - Example: a lung cancer patient has changes in two genes, *KRAS* (G12C) and *STK11*. How do they do on a KRAS drug in routine care?
    - A trial may have too few of these patients to tell.
    - **Real-world data (RWD):** data from routine care, not from a trial.
    - **Clinicogenomic record:** DNA test + medical record + what happened next.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Patient records are an untapped data resource

    | Piece | What it tells you | Form |
    |---|---|---|
    | DNA test | Which genes changed | Table |
    | Medical record | Diagnosis, drugs, where the cancer spread | Mostly free text |
    | Outcomes | How long the patient lived | Dates, often in notes |

    - Most DNA tests in clinics check a set list of genes (a "panel"), not all genes.
    - **The DNA is the easy part. The notes are the hard part.**
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## AI can turn clinical notes into a table for analysis

    **Made-up note:** "CT shows new liver lesions. No evidence of brain metastases. HER2 status not discussed."

    | patient_id | progression | liver | brain | HER2 |
    |---|---|---|---|---|
    | P-001 | yes | yes | no | not mentioned |

    - LLMs can reliable translate notes to structure data.
    - Experts curate the the **schema**.
    - The vocabulary is controlled. **"No" and "not mentioned" are different.**
    - Output is checked against human readers. **Precision:** when it says yes, how often is it right? **Recall:** of the true yes cases, how many does it find?
    - MSK-CHORD used rules and trained language models. All had precision and recall above 0.78 ([Jee et al. 2024](https://www.nature.com/articles/s41586-024-08167-5)).
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## MSK-CHORD

    > "The ubiquity of electronic health records offers a largely untapped data substrate for translational medicine. Although abstraction of key elements from free-text patient visit, radiology, histopathology and procedural notes has traditionally limited analysis, natural language processing (NLP) now allows for automatic annotation of such features"
    > ([Jee et al. 2024](https://www.nature.com/articles/s41586-024-08167-5))

    **24,950 patients. 5 cancer types. Notes turned into data by language models.**
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.vstack([
        mo.md(r"""
    ## MSK-CHORD: predicting survival

    Models that used *all* the data predicted survival best (panel a, bars marked "All").
    """),
        mo.image(
            "https://media.springernature.com/lw1200/springer-static/image/art%3A10.1038%2Fs41586-024-08167-5/MediaObjects/41586_2024_8167_Fig3_HTML.png",
            width="100%",
            alt="Jee et al. 2024, Figure 3: integrated multimodal models predict overall survival",
        ),
        mo.md(r"""
    <small>Figure 3 from Jee et al., <a href="https://www.nature.com/articles/s41586-024-08167-5">Nature 636, 728–736 (2024)</a>, unchanged. License: <a href="https://creativecommons.org/licenses/by-nc-nd/4.0/">CC BY-NC-ND 4.0</a>.</small>
    """),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Panel A: which data best predicts who lives longer?

    - Rows are cancer types. Left: stage I–III. Right: stage IV.
    - Bar height is the **c index**, how well a model ranks patients by risk (0.5 = coin flip, 1.0 = perfect).
    - **All data together wins** in every cancer type.
    - In stage IV, **tumor sites** (read from notes) beat **genomics** alone.
    - With all data, scores range from 0.58 (stage IV pancreas) to 0.83 (stage I–III breast). Helpful, but far from perfect.

    **DNA sequence is useful but notes improve the model.**
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Explore the data:** [MSK-CHORD in cBioPortal](https://www.cbioportal.org/study/summary?id=msk_chord_2024)
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Real-world data is also a business

    | Company | Starts from | Data business |
    |---|---|---|
    | **Tempus** | Its own cancer gene testing | Licenses data to drug makers. "Data and applications" revenue: $108M of $412M in Q3 2026 ([call summary](https://www.gurufocus.com/news/9163848/tempus-ai-inc-tem-q3-2026-earnings-call-highlights-revenue-jumps-23-to-4115-million-as-tempus-ai-inc-tem-raises-fullyear-guidance-on-surging-oncology-and-data-demand)) |
    | **Labcorp** | Lab testing | Announced a real-world data platform with AWS and Datavant. Alzheimer's first, oncology planned ([April 2026](https://www.prnewswire.com/news-releases/labcorp-introduces-ai-powered-real-world-data-platform-with-aws-and-datavant-to-accelerate-alzheimers-research-302741607.html)) |
    | **IQVIA** | Health data and research services | Access to genomic data from 30+ data partners and 4 IQVIA sources, in 50+ countries ([June 2025](https://www.iqvia.com/-/media/iqvia/pdfs/library/publications/unlock-the-keys-to-effective-real-world-data-usage.pdf)) |
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Caveats

    > Cohort entry "is not random and disproportionately represents patients with advanced disease or recent progression."
    > ([Jee et al. 2024](https://www.nature.com/articles/s41586-024-08167-5), Discussion)

    - **Selection bias:** here, "cohort entry" means getting the DNA test. Who gets tested, and when, is not random.
    - **Confounding:** something we did not measure (such as other illnesses) may explain a result.
    - **Extraction errors:** wrong labels can look like clean data.
    - **Hard notes:** on real oncology progress notes (the CORAL benchmark), GPT-4 reached an exact-match F1 of only 0.51 ([Sushil et al.](https://arxiv.org/abs/2308.03853)).
    - **Who is missing:** MSK-CHORD patients come mostly from the New York and New Jersey area. Ancestry gaps matter.
    - **Access:** privacy rules and commercial ownership limit who can use the data.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Demo: from clinical note to table row

    1. Write a **schema**: the columns we want and the values each may take.
    2. Send the note and the schema to an LLM.
    3. Get back data that fits the schema. **It still may be wrong, so check it.**

    The note below is made up. Do not paste real patient data here.
    """)


@app.cell
def _(mo):
    note = mo.ui.text_area(
        value=(
            "62M with stage IV lung adenocarcinoma. NGS: KRAS G12C. "
            "CT shows new liver lesions. No evidence of brain metastases. "
            "HER2 status not discussed."
        ),
        label="Made-up note (edit me)",
        rows=4,
        full_width=True,
    )
    note
    return (note,)


@app.cell
def _(BaseModel, Field, Literal):
    Status = Literal["yes", "no", "not mentioned"]


    class NoteRow(BaseModel):
        """One row of the table. One field per column."""

        stage: Literal["I", "II", "III", "IV", "not mentioned"]
        kras_variant: str = Field(description="For example G12C, or 'not mentioned'")
        progression: Status
        liver_metastasis: Status
        brain_metastasis: Status
        her2_positive: Status

    return (NoteRow,)


@app.cell(hide_code=True)
def _(mo):
    api_key = mo.ui.text(kind="password", label="Anthropic API key")
    extract = mo.ui.run_button(label="Extract")
    mo.hstack([api_key, extract], justify="start")
    return api_key, extract


@app.cell
def _(NoteRow, anthropic, api_key, extract, mo, note):
    mo.stop(not extract.value, mo.md("Enter a key, then click **Extract**."))
    mo.stop(not api_key.value, mo.md("**No API key yet.**"))

    _response = anthropic.Anthropic(api_key=api_key.value).messages.parse(
        model="claude-haiku-5-5",
        max_tokens=2000,
        messages=[
            {
                "role": "user",
                "content": (
                    "Extract the fields from this clinical note. "
                    "Use only what the note says.\n\n" + note.value
                ),
            }
        ],
        output_format=NoteRow,
    )
    mo.stop(
        _response.parsed_output is None,
        mo.md(f"No result. Stop reason: `{_response.stop_reason}`"),
    )
    mo.ui.table([_response.parsed_output.model_dump()], selection=None)


if __name__ == "__main__":
    app.run()
