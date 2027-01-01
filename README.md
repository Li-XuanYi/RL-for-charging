# MBA-RL for battery charging

The active manuscript on `kfc` is prepared for the **Journal of Energy Storage**. Open the [submission package](JES_Submission_90/README.md) for the manuscript, LaTeX archive, cover letter, highlights and supporting data. The [author checklist](JES_Submission_90/04_Author_Review/Author_Checks_zh.md) covers the submission forms and file checks.

The article uses Elsevier's CAS double-column LaTeX template and numbered references. The editable source includes five appendices with experimental details and additional results. The earlier [Energy package](Energy_Submission_90/) is retained separately for reference.

## Build

Run this command in the repository root or in a fresh directory containing the extracted [LaTeX archive](JES_Submission_90/01_Manuscript/Manuscript_Source.zip).

```powershell
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The root source uses `main.tex`, `sections/`, `figures/`, `thumbnails/`, the CAS class and style, `elsarticle-num.bst` and `references.bib`. The archive places all files together and uses numbered artwork names. The [submission PDF](JES_Submission_90/01_Manuscript/Manuscript.pdf) is built from this archive.

## Research data

The [public repository](https://github.com/kfckkkvivo648/MBA-RL-Battery-Charging-Data) contains the discharge measurements, cell fits and charging evaluations used in the main text. The [research archive](JES_Submission_90/03_Research_Data/Research_Data.zip) also contains records for the appendix tables. Extract it and run `python -B verify.py` to check the recorded statistics and file checksums.
