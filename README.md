# MBA-RL Paper — Elsevier Energy

The top-level manuscript is formatted with Elsevier's CAS double-column LaTeX template. The previous T-ASE worktree is kept separately at `RL-for-charging-paper-upload` and is not modified by this Energy-format branch.

## Structure

```text
.
|-- figures/             # Figures referenced by the manuscript
|-- sections/            # Section-level LaTeX sources
|-- cas-dc.cls           # Elsevier CAS double-column class
|-- cas-common.sty       # Elsevier CAS shared macros
|-- elsarticle-num.bst   # Elsevier numbered bibliography style
|-- thumbnails/          # Small class-provided front-matter artwork
|-- highlights.txt       # Separate Energy highlights file
|-- main.tex             # Energy manuscript entry point
`-- references.bib       # Bibliography database
```

The manuscript uses CAS double-column layout, A4 paper, numbered citations, and Elsevier's citation-order bibliography style. Author and affiliation information is included in the front matter. Bing-Chuan Wang is currently marked as the sole corresponding author to match Energy's one-corresponding-author requirement; confirm this before submission. Revision markup macros render as ordinary text.

## Compile

Run from the repository root:

```powershell
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

`highlights.txt` is kept separate from the manuscript source for upload as an editable Highlights file. The Chinese checklist records remaining author confirmations, including the current word-count estimate and declarations. Do not treat it as manuscript text.

The compiled manuscript PDF and auxiliary files are generated locally and are not intended to be committed. PDF files under `figures/` are source figures required for compilation.
