# FPCA+VAR vs FAE+VAR: simulation study (Python)

Simulation study comparing functional PCA (FPCA) and the functional autoencoder (FAE), each followed by a VAR(1)
model on the latent scores, for reconstruction and forecasting of functional time series.

## Contents

| File | Description |
|---|---|
| `FAE_vs_FPCA_Simulation.ipynb` | Main notebook (shown with all outputs): writes the three modules below, generates the data, tunes and fits FPCA+VAR and FAE+VAR, computes the oracle forecast, writes all tables and figures |
| `sim_core.py` | Data generation (linear and nonlinear amplitude--phase benchmarks), FPCA+VAR, FAE+VAR, oracle forecast, error measures |
| `run_cell.py` | Runs one (benchmark, K, B, FAE setting) job on a block of replications |
| `post.py` | LaTeX tables and boxplot figures |
| `requirements.txt` | Package versions used |
| `results_cache.tar.gz` | Finished tuning and simulation runs (`tuning/`, `sim_results/`) |
| `results/` | Tables, figures and per-replication results produced by the notebook |

The three `.py` files are also written by the first cells of the notebook; they are included here for reading.

## Design

* $N=500$ curves on $J=100$ grid points; the last $L=5$ curves are held out for forecasting.
* Linear benchmark: stationary latent VAR(1), $d=5$, mapped linearly to 12 cubic B-splines; $\sigma_h=0.028$, $\sigma_\eta=0.14$.
* Nonlinear amplitude--phase benchmark: $d=5$, linear trend plus stationary AR(1) fluctuation; $\sigma_h=0.028$, $\sigma_\eta=0.010$.
* $K\in\{3,5,7\}$, $B\in\{8,10,12,14,16\}$, $R=100$ replications (seeds 20001--20100).
* FAE ($B\to128\to K\to128\to B$, tanh) tuned per benchmark and $(K,B)$ from four candidate settings on six pilot replications (seeds 90001--90006).
* Oracle forecast: conditional mean given the true latent state at the forecast origin (exact for the linear benchmark,
  2000 Monte Carlo paths for the nonlinear benchmark); its median is the dashed line in the forecast panels.

## How to run

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 FAE_vs_FPCA_Simulation.ipynb
```
(or open the notebook and run all cells).

* **Quick (a few minutes):** first run `tar xzf results_cache.tar.gz` in this folder. The notebook then reads the
  finished runs from `tuning/` and `sim_results/` instead of refitting, and recreates all tables and figures.
* **From scratch:** without the cache, the notebook fits everything: 720 tuning fits and 3000 simulation fits.
  This took about 45 minutes on 70 CPU cores (roughly 6--8 hours on 8 cores). The number of parallel workers is
  `N_WORKERS` in the Settings cell (default: number of cores minus one).

All random numbers are seeded, so the results are reproduced on the same software versions; other library versions
or hardware may change the last digits.

## Outputs (`results/`)

* `table_recon.tex`, `table_forecast.tex`: mean (SD) relMSE over 100 replications; the smaller mean of each FPCA/FAE pair is in bold.
* `table_recon_mse.tex`, `table_forecast_mse.tex`: the same with plain MSE.
* `table_theory.tex`: theoretical floors at $B=12$ versus simulated reconstruction error.
* `boxplots_relMSE_log.pdf/.png`: four-panel boxplots of relMSE (log scale) with the oracle forecast median;
  `boxplots_MSE_log.pdf/.png`: the same for MSE; `example_curves.pdf`: example curves of both benchmarks.
* `sim_results_both_R100.csv` (one row per benchmark, K, B and replication), `oracle_forecast.csv`, `fpca_win_rates.csv`.

## Relation to the R package DHAE

This notebook is an independent Python implementation of the simulation design. The numbers reported in the paper
were produced with the R package DHAE (<https://github.com/mmadoliat/DHAE>, `inst/reproducibility/simulation`).
The two implementations use different random-number generators, so their numbers are similar but not identical.
