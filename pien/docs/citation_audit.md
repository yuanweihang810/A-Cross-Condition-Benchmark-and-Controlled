# PIEN Manuscript Citation Audit

Audit date: 26 December 2026

## Scope and method

The audit covered all 36 entries in `references.bib`, every `\cite{...}` key
in `main.tex`, the generated `main.bbl`, and the printed bibliography in
`main.pdf`. Bibliographic fields were checked against primary publisher
records, Crossref/DOI handles, DataCite/arXiv metadata, official proceedings
pages, and the author's public dataset and repository metadata. Each citation
was also read in its sentence context.

Result: 36 BibTeX entries, 36 cited entries, 36 printed references, no missing
or unresolved keys, and no unused entries.

## Corrections applied

1. **`szegedy2016rethinking`**: the previous author list incorrectly included
   Alex Alemi and omitted Jon Shlens and Zbigniew Wojna. The corrected order is
   Christian Szegedy, Vincent Vanhoucke, Sergey Ioffe, Jon Shlens, and
   Zbigniew Wojna. The entry is now cited where label smoothing is specified,
   which is the technique introduced in that paper.
2. **`yuan2026ccfer`**: the previous title was not the title of the linked
   release. The record now uses the repository's official title and is
   labelled as the CC-FER dataset and software repository.
3. **`yuan2026cale`**: added the official Zenodo record for the released
   cross-condition dataset (`10.5281/zenodo.23252243`). The dataset paragraph
   now distinguishes the released CALE training set from the CC-FER protocol
   and software artifacts.
4. **`bouthillier2021accounting`**: upgraded from an arXiv-only record to the
   formal MLSys 2021 proceedings record, volume 3, pages 747--769.
5. **`gu2023mamba`**: upgraded from the arXiv record to the formal COLM 2024
   proceedings record (`10.52202/087200-0020`).
6. **`malinin2018predictive`**: removed the Cambridge repository DOI from a
   NeurIPS proceedings entry and linked the official NeurIPS record instead.

## Citation-context corrections

- Moved Poria et al. to the affective-computing background sentence rather
  than using it as direct evidence for CNN visual fronts.
- Distinguished the input-independent structured transition of S4 from the
  input-dependent selective transition of Mamba.
- Described Bouthillier et al. as evidence about machine-learning benchmark
  variance and Henderson et al. as evidence about deep reinforcement
  learning, instead of attributing both to deep reinforcement learning.

## Verification matrix

| Reference key | Checked scope | Status |
|---|---|---|
| `bajcsy1988active` | authors, venue, volume/pages, DOI | Verified |
| `bajcsy2018revisiting` | authors, formal issue year, volume/pages, DOI | Verified |
| `poria2017review` | authors, venue, volume/pages, DOI, context | Corrected context |
| `vaswani2017attention` | authors, NeurIPS 30, pages, arXiv | Verified |
| `dosovitskiy2021image` | authors, ICLR 2021, arXiv | Verified |
| `katharopoulos2020transformers` | authors, PMLR 119, pages, arXiv | Verified |
| `beltagy2020longformer` | authors, preprint form, arXiv | Verified |
| `choromanski2021rethinking` | authors, ICLR 2021, arXiv | Verified |
| `gu2022efficiently` | authors, ICLR 2022, arXiv | Verified |
| `gu2023mamba` | authors, title, DOI, formal venue | Upgraded |
| `liu2022convnet` | authors, CVPR 2022, pages, DOI | Verified |
| `mollahosseini2019affectnet` | authors, journal, volume/pages, DOI | Verified |
| `li2017rafdb` | authors, CVPR 2017, pages, DOI | Verified |
| `barsoum2016fer2013` | authors, ICMI 2016, pages, DOI | Verified |
| `lopes2017fer` | authors, journal, volume/pages, DOI | Verified |
| `li2020deep` | authors, formal 2022 issue, volume/pages, DOI | Verified |
| `sensoy2018evidential` | authors, NeurIPS 31, pages, arXiv | Verified |
| `malinin2018predictive` | authors, NeurIPS 31, pages, official URL | DOI normalized |
| `lakshminarayanan2017simple` | authors, NeurIPS 30, pages, arXiv | Verified |
| `guo2017calibration` | authors, PMLR 70, pages, arXiv | Verified |
| `neo2023ferc` | authors, title, arXiv identifier | Verified |
| `ha2018world` | authors, arXiv and Zenodo DOI | Verified |
| `bouthillier2021accounting` | all 17 authors, MLSys 3, pages | Upgraded |
| `henderson2018deep` | authors, AAAI 32, DOI | Verified |
| `roberts2017cross` | all 14 authors, venue, volume/pages, DOI | Verified |
| `dietterich1998approximate` | author, venue, volume/pages, DOI | Verified |
| `varma2006bias` | authors, venue, article number, DOI | Verified |
| `efron1993introduction` | authors, publisher, year, ISBN | Verified |
| `yuan2026cale` | creator, title, version, Zenodo DOI | Added |
| `yuan2026ccfer` | author, title, URL, release description | Corrected |
| `sun2026sadl` | all 10 authors, title, arXiv identifier | Verified |
| `sun2026intact` | all 20 authors, title, arXiv identifier | Verified |
| `loshchilov2019decoupled` | authors, ICLR 2019, arXiv | Verified |
| `szegedy2016rethinking` | authors and order, CVPR 2016, pages, DOI | Corrected |
| `lake2017building` | authors, formal 2017 volume, article, DOI | Verified |
| `chollet2019measure` | author, title, arXiv identifier | Verified |

## Build result

- LaTeX warnings: 0
- Undefined citations or references: 0
- BibTeX warnings are limited to absent page ranges for six conference or
  preprint-style entries (`dosovitskiy2021image`,
  `choromanski2021rethinking`, `gu2022efficiently`, `gu2023mamba`,
  `henderson2018deep`, and `loshchilov2019decoupled`); those works do not have
  page ranges in the citation records used and the warnings are non-blocking.
- All PDF fonts are embedded.
