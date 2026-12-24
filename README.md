# Regime-Switching Langevin Monte Carlo Algorithms

Numerical experiment code for *Regime-Switching Langevin Monte Carlo Algorithms* by Xiaoyu Wang, Yingli Wang, and Lingjiong Zhu.

The script reproduces the Gaussian sampling, synthetic Bayesian linear regression, and Bayesian logistic regression experiments on the Iris dataset. It writes PDF figures, numerical results in JSON format, and the numerical table rows in LaTeX.

## Run the experiments

Python 3.9 or later is required, with NumPy, SciPy, and Matplotlib.

```bash
python -m pip install numpy scipy matplotlib
python code/run_paper_experiments.py --output-dir results
```

The experiment parameters and random seeds are specified in the script. The Gaussian and synthetic regression experiments generate their inputs as described in the paper. All figures and result files will be written to `results/` when the command above completes.

## Iris data

The file `code/data/bezdekIris.data` is the corrected Iris dataset from the UCI Machine Learning Repository, included for reproducibility.

Fisher, R. A. (1936). *Iris* [Dataset]. UCI Machine Learning Repository. [https://doi.org/10.24432/C56C76](https://doi.org/10.24432/C56C76).

The dataset is distributed under the [Creative Commons Attribution 4.0 International license](https://creativecommons.org/licenses/by/4.0/).
