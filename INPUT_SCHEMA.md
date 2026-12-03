# Published input specification

The sole input is the static numerical XLSX supplementary workbook distributed with the journal article. `prepare_tables.py` lists the worksheets used by the analyses, under their final published identifiers. No external workbook relationships, embedded objects, macros or formulas are accepted in used worksheets. All generated CSV files are local intermediate or result files, not additional inputs.

## Data provenance
- S2: baseline hematology and growth factor concentrations.
- S3: PRP characterization.
- S4–S11: platelet longitudinal observations; S14G: reported flag classifications.
- S15–S16: growth factor longitudinal concentrations.
- S12–S14, S17–S33: reported numerical results used for verification.
- S1B: reported ELISA precision summary (arithmetic checks only; full technical precision is outside the computational scope).

The manuscript and supplementary figures are reference publications, not executable inputs. The code neither requests nor reads any other study file.
