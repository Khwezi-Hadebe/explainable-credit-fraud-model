# Next steps for Ziyanda

Everything in this project runs locally with no accounts or credentials. These are the things
left to do by hand.

## 1. Run it yourself once

```bash
make setup
make test      # expect 51 passed
make data      # downloads 5.5 MB from archive.ics.uci.edu
make train     # about 10 seconds; prints PR-AUC 0.579 and threshold 0.15
make app       # http://localhost:8501
```

The committed `reports/results.md` and figures came from this exact run (seed 42). LightGBM
results can differ very slightly between machines and CPU thread counts; if your numbers move
in the third decimal, re-run `make train` and commit the regenerated `reports/` so the README
and report agree.

## 2. Screenshots

Capture the six dashboard screenshots listed in `docs/screenshots/README.md`, save them in
`docs/screenshots/`, and add `01-overview.png` near the top of `README.md`. I could not capture
them myself: headless Chrome only recorded Streamlit's loading skeleton. The dashboard itself
was checked with Streamlit's AppTest harness (every tab renders, the slider updates the page)
and by starting the server and hitting its health endpoint.

## 3. Check before you push

- Push the five commits one at a time, in order. Each one passes `make test` and `make lint`.
- Read the Results and Limitations sections of the README and make sure you are comfortable
  explaining the 5:1 cost ratio and why it flags half the book. That is the most likely
  interview question.
- The POPIA section 71 and National Credit Act wording is my plain-language summary, not legal
  advice. Check it reads the way you want before sharing.

## 4. Things that were not verified

- **macOS without Homebrew's libomp.** LightGBM is loaded with scikit-learn's bundled libomp via
  `DYLD_FALLBACK_LIBRARY_PATH`, set by the Makefile. This worked on this Intel Mac. If you install
  `brew install libomp`, the Makefile skips the workaround automatically.
- **Linux and Windows.** Not run. Linux LightGBM wheels include OpenMP, so `make` targets should
  work as they are. On Windows, use WSL or run the `uv run python -m credit_risk ...` commands
  directly.
- **Fonts.** The dashboard loads Inter and Space Grotesk from Google Fonts; offline it falls back
  to the system sans-serif.

## 5. Optional extensions (good interview talking points)

- Fairness mitigation with fairlearn's `ThresholdOptimizer`, reporting the cost of closing the
  age gap.
- Probability calibration and a population stability index check.
- A short write-up or LinkedIn post on "why 0.5 is the wrong threshold".
