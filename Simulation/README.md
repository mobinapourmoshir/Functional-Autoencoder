# Simulation study: FPCA+VAR vs FAE+VAR

Code and results for the simulation study of *Functional Autoencoders with Shared Temporal Latent Dynamics for Forecasting*
(M. Pourmoshir, M. Maadooliat, H. Haghbin).

## Contents

| File | Description |
|---|---|
| `FAE_vs_FPCA_Simulation_paper.ipynb` | Main notebook: writes the three modules below, generates the data, tunes and fits FPCA+VAR and FAE+VAR, writes all tables and figures |
| `FAE_vs_FPCA_Simulation_paper_executed.ipynb` | The same notebook with all outputs |
| `sim_core.py` | Data generation (linear and nonlinear amplitude--phase benchmarks), FPCA+VAR, FAE+VAR, error measures |
| `run_cell.py` | Runs one (benchmark, K, B, FAE setting) job on a block of replications |
| `post.py` | LaTeX tables and boxplot figure |
| `results_cache.tar.gz` | Cached per-replication results (`sim_results/`) and pilot tuning runs (`tuning/`) |
| `requirements.txt` | Package versions used |
| `outputs/` | All tables, figures and per-replication results (see below) |

`outputs/`:

* `table_recon.tex`, `table_forecast.tex`: reconstruction and forecasting relMSE, mean (sd) over 100 replications, lower mean in bold.
* `table_recon_mse.tex`, `table_forecast_mse.tex`: the same with plain MSE.
* `table_theory.tex`: theoretical floors $R_{K,B}$, noise term and $R_{\beta,B}$ versus simulated reconstruction error at $B=12$.
* `boxplots_relMSE_log.pdf/.png`: four-panel boxplot figure of relMSE (log scale); `boxplots_MSE_log.pdf/.png`: same for MSE.
* `example_curves.pdf`: example clean and noisy curves of both benchmarks.
* `sim_results_both_R100.csv`: one row per benchmark, $K$, $B$ and replication (relMSE and MSE of both methods); `fpca_win_rates.csv`: share of replications where FPCA has the smaller error.

## Design

* $N=500$ curves on $J=100$ grid points; the last $L=5$ curves are held out for forecasting ($T=495$).
* Linear benchmark: stationary latent VAR(1) with $d=5$ (spectral radius 0.98, 300 burn-in steps), mapped linearly to 12 cubic B-splines; $\sigma_h=0.028$, $\sigma_\eta=0.14$.
* Nonlinear amplitude--phase benchmark: $d=5$ latent process, linear trend plus stationary AR(1) fluctuation ($\rho=0.99$, sd 0.4); $\sigma_h=0.028$, $\sigma_\eta=0.010$.
* Fitted dimensions $K\in\{3,5,7\}$, basis dimensions $B\in\{8,10,12,14,16\}$, $R=100$ replications (seeds 20001--20100).
* FAE: $B\to128\to K\to128\to B$ with tanh, Adam (weight decay $10^{-6}$), batch size 64, at most 1500 epochs, epochs chosen on a chronological 85/15 split and refitted on all 495 curves. Learning rate, initialization scale and smoothness penalty are chosen per benchmark and $(K,B)$ from four candidates on six pilot replications (seeds 90001--90006).
* VAR(1) with intercept and ridge $10^{-6}$ for both methods. relMSE = MSE / variance of the noise-free reference curves.

## How to reproduce

```bash
python -m venv env && source env/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 FAE_vs_FPCA_Simulation_paper.ipynb
```

* **From scratch:** the full run (tuning plus 100 replications) takes about 45 minutes on 70 CPU cores; set `N_WORKERS` in the Settings cell for your machine.
* **From the cache (a few minutes):** run `tar xzf results_cache.tar.gz` in this folder first; finished jobs are then read from `sim_results/` and `tuning/` instead of being refitted.

All random numbers are seeded, so a fresh run reproduces the cached results on the same software stack; results from other library versions or hardware can differ in the last digits.
