# Manuscript values

`manuscript_reported_values.csv` lists the 345 values printed in the manuscript, transcribed from the LaTeX source
with the section and sentence they come from: every number of Tables III–V (equal exact-solve budget, hypotheses,
equal wall-clock time), the measured columns and budgets of Table II (network sizes, instances, seeds, budgets, solve
time; its settings n and K are shown, not compared; Table I is the notation), the note of Table III and the
quantities quoted in the text, including those of the recovery example of Fig. 1.
They are **test expectations only**: no table, figure or number of the notebook is built from them.
`src/ise571_repro/manuscript.py` regenerates each value from the run records (or reads it from the pipeline table that
computed it) and `compare_with_manuscript` checks agreement at the printed precision (half a unit of the last printed
digit; one significant digit for values printed as powers of ten; inequalities such as `<1e-100` as inequalities).
Run `python scripts/verify_manuscript_numbers.py`.

`verification_run/` holds the record of the notebook run whose outputs are saved in the notebook: machine, package
versions and the result of every check (see its README).
