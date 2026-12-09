# Manuscript values

`manuscript_reported_values.csv` lists the 318 result values printed in the manuscript, transcribed from the LaTeX
source with the sentence they come from: every number of Tables II–IV, the measured columns of Table I (network sizes,
instances, seeds, solve time; its design settings n, K and budget come from the plan code and are shown, not compared),
the notes of Table II and the result quantities quoted in the text.
They are **test expectations only**: no table, figure or number of the notebook is built from them.
`src/ise571_repro/manuscript.py` regenerates each value from the run records (or reads it from the pipeline table that
computed it) and `compare_with_manuscript` checks agreement at the printed precision (half a unit of the last printed
digit; one significant digit for values printed as powers of ten; inequalities such as `<1e-100` as inequalities).
Run `python scripts/verify_manuscript_numbers.py`.

`verification_run/` holds the record of the notebook run whose outputs are saved in the notebook: machine, package
versions and the result of every check (see its README).
