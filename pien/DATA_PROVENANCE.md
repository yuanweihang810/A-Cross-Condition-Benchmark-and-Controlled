# Data Provenance and Governance

Date: 26 December 2026

## Source and ethics statement

According to the dataset creator, Weihang Yuan, the source images were
obtained from publicly available film/television and short-video content.
No human-subject recruitment, interaction, intervention, or collection of
private participant information was performed for this study. The author
attests that the data use raises no ethics issue.

The derived CALE/CC-FER benchmark is publicly archived at:

https://doi.org/10.5281/zenodo.23252243

The Zenodo record is version v1.0, published 2026-10-09, and declares the
CC-BY-4.0 license. Users remain responsible for following the terms of the
original public content sources when reusing the images.

## Dataset structure

- Seven classes: angry, disgust, fear, happy, natural, sad, surprise.
- 1,512 source instances × 20 released views = 30,240 training images.
- Each non-original view independently samples rotation in
  `[-11°, 11°]`, translation in `[-0.08, 0.08]` image width, and scale in
  `[0.95, 1.05]`.
- The nominal generator regimes are dark, bright, Gaussian-blurred
  (`lowres` code token), and standard, plus one original view.
- PIEN removes same-class duplicates and cross-class source-group conflicts
  and retains 1,283 source groups, or 25,660 views.
- The independent 173-instance multi-label test set is archived with the
  dataset but is not used in any PIEN experiment.

## Reconstructed observable strata

The original per-view generation log was not preserved. The released loader
therefore reconstructs strata after grayscale conversion and resizing to
64 × 64:

1. the five lowest mean-brightness transformed views become dark;
2. the five highest become bright;
3. five of the remaining nine with the lowest mean absolute Laplacian energy
   become the low-Laplacian/blur stratum;
4. the remaining four plus the original view become standard.

The nominal `lowres` code path uses Gaussian blur. The paper therefore calls
this an observable low-Laplacian/blur stratum rather than a verified physical
low-resolution label. The factor audit reports a 49.8% overlap between blur
views and above-median instance brightness, so brightness and Laplacian
detail are not assumed to be perfectly orthogonal.

## Missing metadata

The public derived release does not provide audited subject-level demographic
totals, pairwise annotation-agreement statistics, or per-image annotator
identities. No demographic-parity or inter-annotator-reliability claim is
made in the PIEN manuscript.
