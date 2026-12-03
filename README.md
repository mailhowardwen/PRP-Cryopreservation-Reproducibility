# PRP cryopreservation — numerical reproducibility code

This code accompanies *Predicting Post-Thaw Growth Factor Concentrations in Cryopreserved Platelet-Rich Plasma: A Donor-Level Comparison of Baseline Predictors*.

## Sole input
Use the numerical supplementary workbook (Supplementary Tables S1–S33) distributed with the journal article. The workbook is not bundled with this code. The designated workbook is identified by SHA-256 in `run_all.py`; an unmatched file is rejected. Publication identifiers should be supplied by the journal record. No DOI or article URL is asserted before publication.

## Reproduce
Use Python 3.13.5 and the versions in `requirements.txt`. In an environment with the specified packages installed, execute:

```sh
python run_all.py --supplement /path/to/supplement.xlsx --output /path/to/new-output
```

Paths above are illustrative local paths. The output directory must be new and outside the code directory. Intermediate tables are derived solely from the supplied workbook, held in a temporary directory, and removed at exit. The workbook is never modified. Use `--skip-figures` to run numerical analyses only. Figure rendering uses locally available fonts (Noto Serif CJK JP preferred); font files are not included. The analysis does not access the internet, other accounts, or remote storage. No account, API token, connector, authentication, or additional data access is required. The supported entry point is `run_all.py`; internal modules consume only its generated tables. Installing dependencies may require access to the normal package distribution service.

## Scope
The workflow recalculates the published numerical analyses: platelet and growth factor mixed-effects contrasts, omnibus tests, flag analyses, donor-level statistics, PCA, strictly nested LODO prediction and comparator models, sensitivity refits, and fixed-seed resampling. Verification compares regenerated results with published supplementary reference tables. Numerically regenerated plots may differ in layout from the published figures. Microscopy figures and full assay-record traceability are outside the scope of this code; consult the published article and supplementary materials. No additional input is requested.

Two independent REML checks show small numerical tolerance exceptions (platelet contrast SE and growth factor Holm p); the primary significance classifications agree. Inspect the verification output rather than interpreting execution alone as evidence of exact numerical agreement. This is computational reproduction, not external clinical validation.

## Release note
Release only when the designated workbook is available with the published article and its checksum has been confirmed. If the journal changes the workbook bytes, validate the new version before updating the checksum. No software license or DOI is asserted here.
