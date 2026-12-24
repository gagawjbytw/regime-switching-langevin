"""Reproduce the numerical section of arxiv/regime-switching-langevin.tex.

Run with Python 3.9+ and NumPy, SciPy, and Matplotlib installed.
"""

import argparse
import json
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from numpy.polynomial.legendre import leggauss
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import minimize
from scipy.special import expit, gammaincinv, logsumexp, ndtr, ndtri
from scipy.stats import qmc, t


Q = np.array([[-3.0, 3.0], [1.0, -1.0]])
WEIGHTS = np.array([0.25, 0.75])
BETA = np.array([0.7, 1.7])
FRICTION = np.array([2.0, 2.1])
GAMMA = 2.0
SPEEDS = (0.2, 1.0, 4.0)
ALGORITHMS = ("RS-LMC", "RS-KLMC", "FRS-KLMC")
UNIFORM_IID = "Uniform i.i.d."
CONTROLS = ("c=0.2", "c=1", "c=4", UNIFORM_IID, "Fixed mean")
STYLES = (
    ("#c55a11", "-"), ("#227a73", "-"), ("#2865aa", "-"),
    ("#8a4192", "--"), ("#303030", ":"),
)
STEPSIZES = (0.02, 0.01, 0.005)
PLOT_STEP = 20
GAUSSIAN_HORIZON = 30
PATHS = 1024
REPLICATES = 4
PATH_SEED = 20261207
CHECK_SEED = 20261211
CHECK_PATHS = 4096
REGRESSION_SEED = 42
IRIS_DATA = Path(__file__).resolve().parent / "data" / "bezdekIris.data"
IRIS_PRIOR_VARIANCE = 2.0
IRIS_BUDGETS = (100, 200, 400, 800, 1600, 3200, 6400)
IRIS_GROUPS = 8
IRIS_CHAINS_PER_GROUP = 16
IRIS_CHAIN_SEED = 513
IRIS_REFERENCE_SEEDS = (701, 702)
IRIS_REFERENCE_POWER = 16
IRIS_REFERENCE_DF = 8
IRIS_TUNING_BUDGET = 6400
IRIS_SCREEN_BUDGET = 3200
IRIS_SCREEN_SEED = 1901
IRIS_PILOT_SEED = 2477
IRIS_EVALUATION_SEED = 3071
IRIS_EVALUATION_GROUPS = 32
IRIS_TUNING_CHAINS_PER_GROUP = 16
IRIS_SWITCHING_SCALES = (0.01, 0.07, 0.17, 0.32)
IRIS_BETA_GRIDS = ((0.7, 1.7), (0.1, 1.9))
QUANTILE_NODES = 64
QUANTILE_LIMIT = 8
NOISE_NODES, NOISE_WEIGHTS = leggauss(12)
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "arxiv" / "figures"


def uniform_iid_regimes(size):
    weights = np.full(size, 1 / size)
    return weights, np.tile(weights, (size, 1))


def schedule(algorithm, control, eta):
    """Return the grid, initial regime law and transition matrix."""
    values = FRICTION if algorithm == "FRS-KLMC" else BETA
    if control == "Fixed mean":
        return np.array([WEIGHTS @ values]), np.ones(1), np.ones((1, 1))
    if control == UNIFORM_IID:
        weights, transition = uniform_iid_regimes(len(values))
        return values, weights, transition
    speed = float(control.split("=")[1])
    transition = np.eye(len(WEIGHTS)) + eta * speed * Q
    if np.any(transition < 0):
        raise ValueError(f"Invalid regime transition for eta={eta} and c={speed}")
    return values, WEIGHTS, transition


def kinetic_update_coefficients(algorithm, grid, eta, fixed_friction=GAMMA):
    coefficients = []
    covariance = []
    for value in grid:
        step, gamma = (eta, value) if algorithm == "FRS-KLMC" else (eta * value, fixed_friction)
        psi0 = np.exp(-gamma * step)
        psi1 = -np.expm1(-gamma * step) / gamma
        psi2 = (step - psi1) / gamma
        times = step * (NOISE_NODES + 1) / 2
        kernels = np.stack((-np.expm1(-gamma * times) / gamma, np.exp(-gamma * times)))
        coefficients.append((psi0, psi1, psi2))
        covariance.append(gamma * step * (kernels * NOISE_WEIGHTS) @ kernels.T)
    return np.array(coefficients), np.array(covariance)


def modal_maps(algorithm, grid, curvature, eta):
    """Return the linear map and innovation covariance in (position, velocity) order."""
    curvature = np.asarray(curvature)
    if algorithm == "RS-LMC":
        steps = eta * grid[:, None]
        maps = (1 - steps * curvature)[..., None, None]
        noise = np.broadcast_to(2 * steps[..., None, None], maps.shape)
        return maps, noise

    coefficients, covariance = kinetic_update_coefficients(algorithm, grid, eta)
    maps = np.empty((len(grid), len(curvature), 2, 2))
    for regime, (psi0, psi1, psi2) in enumerate(coefficients):
        maps[regime, :, 0, 0] = 1 - curvature * psi2
        maps[regime, :, 0, 1] = psi1
        maps[regime, :, 1, 0] = -curvature * psi1
        maps[regime, :, 1, 1] = psi0
    return maps, np.broadcast_to(covariance[:, None], maps.shape)


def zero_mean_gaussian_w2(variances, quadrature):
    """Integrate squared quantile differences for a centered Gaussian mixture."""
    centers, weights, probabilities = quadrature
    sd = np.sqrt(variances)
    if np.all(sd == sd[0]):
        return abs(sd[0] - 1)

    # The smallest and largest component quantiles bracket the mixture quantile.
    lower, upper = centers * sd.min(), centers * sd.max()
    x = centers * np.sqrt(variances.mean())
    for _ in range(40):
        standardized = x[:, None] / sd
        residual = ndtr(-standardized).mean(axis=1) - probabilities
        density = (np.exp(-0.5 * standardized**2) / sd).mean(axis=1) / np.sqrt(2 * np.pi)
        update = residual / density
        converged = np.abs(update) <= 5e-13 * (1 + np.abs(x))
        if np.all(converged):
            return np.sqrt(weights @ (x - centers)**2)
        lower = np.where(residual > 0, x, lower)
        upper = np.where(residual < 0, x, upper)
        proposal = x + update
        next_x = np.where((proposal >= lower) & (proposal <= upper), proposal, (lower + upper) / 2)
        x = np.where(converged, x, next_x)
    raise ArithmeticError("Gaussian mixture quantile iteration did not converge")


def quantile_rule(nodes, limit):
    x, weight = leggauss(nodes)
    x = limit * (x + 1) / 2
    # The two symmetric half-lines contribute equally.
    return x, limit * weight * np.exp(-x**2 / 2) / np.sqrt(2 * np.pi), ndtr(-x)


def position_variances(algorithm, control, eta, checkpoints, paths, seed):
    """Average over Gaussian innovations analytically for each sampled regime path."""
    grid, weights, transition = schedule(algorithm, control, eta)
    maps, noise = modal_maps(algorithm, grid, [1], eta)
    maps, noise = maps[:, 0], noise[:, 0]
    paths = 1 if len(grid) == 1 else paths
    rng = np.random.default_rng(seed)
    regime = rng.choice(len(grid), size=paths, p=weights)
    position = np.diag([4.0]) if algorithm == "RS-LMC" else np.diag([4.0, 1.0])
    covariance = np.broadcast_to(position, (paths, *position.shape))
    last = 0
    for k in checkpoints:
        for _ in range(last, k):
            step_map = maps[regime]
            covariance = step_map @ covariance @ step_map.swapaxes(-1, -2) + noise[regime]
            if len(grid) > 1:
                regime = (rng.random(paths) >= transition[regime, 0]).astype(int)
        yield covariance[:, 0, 0]
        last = k


def gaussian_experiment():
    quadrature = quantile_rule(QUANTILE_NODES, QUANTILE_LIMIT)
    refined = quantile_rule(2 * QUANTILE_NODES, QUANTILE_LIMIT)
    steps = np.arange(0, round(GAUSSIAN_HORIZON / STEPSIZES[0]) + 1, PLOT_STEP)
    curves, terminal = {}, {}
    max_quadrature_change = 0.0
    for algorithm in ALGORITHMS:
        curves[algorithm], terminal[algorithm] = {}, {}
        for control in CONTROLS:
            print(f"Gaussian benchmark | {algorithm} | {control}", flush=True)
            terminal[algorithm][control] = []
            for eta in STEPSIZES:
                final_step = round(GAUSSIAN_HORIZON / eta)
                checkpoints = steps if eta == STEPSIZES[0] else [final_step]
                repeats = 1 if control == "Fixed mean" else REPLICATES
                runs = []
                for replicate in range(repeats):
                    variances = position_variances(
                        algorithm, control, eta, checkpoints, PATHS, PATH_SEED + replicate
                    )
                    errors = [zero_mean_gaussian_w2(var, quadrature) for var in variances]
                    runs.append(errors)
                if eta == STEPSIZES[0]:
                    curves[algorithm][control] = {
                        "mean": np.mean(runs, axis=0).tolist(),
                        "sd": np.std(runs, axis=0, ddof=1).tolist() if repeats > 1 else None,
                    }
                terminal[algorithm][control].append(float(np.mean(runs, axis=0)[-1]))

    longer_horizon = []
    for eta in STEPSIZES:
        variance, = position_variances(
            "FRS-KLMC", "c=1", eta, [round(60 / eta)], CHECK_PATHS, CHECK_SEED
        )
        error = zero_mean_gaussian_w2(variance, quadrature)
        refined_error = zero_mean_gaussian_w2(variance, refined)
        longer_horizon.append(refined_error)
        max_quadrature_change = max(max_quadrature_change, abs(refined_error - error))
    stationary = []
    for eta in (*STEPSIZES, 0.0025, 0.00125):
        maps, noise = modal_maps("FRS-KLMC", [GAMMA], [1], eta)
        covariance = solve_discrete_lyapunov(maps[0, 0], noise[0, 0])
        stationary.append([eta, abs(np.sqrt(covariance[0, 0]) - 1)])
    return {
        "steps": steps.tolist(), "curves": curves, "stepsizes": STEPSIZES,
        "terminal": terminal, "frs_longer_horizon": longer_horizon,
        "frs_constant_stationary": stationary, "max_quadrature_change": max_quadrature_change,
    }


def regression_experiment():
    rng = np.random.default_rng(REGRESSION_SEED)
    design = rng.normal(0, np.sqrt(0.5), size=(80, 3))
    response = design @ [1.0, -0.7, 0.5] + rng.normal(0, 0.5, len(design))
    precision = 4 * design.T @ design + np.eye(3)
    posterior_mean = np.linalg.solve(precision, 4 * design.T @ response)
    eigenvalues, eigenvectors = np.linalg.eigh(precision)
    curvature = eigenvalues / eigenvalues[0]
    initial_position = -np.sqrt(eigenvalues[0]) * (eigenvectors.T @ posterior_mean)
    eta = STEPSIZES[0]
    steps = np.arange(0, round(GAUSSIAN_HORIZON / eta) + 1, PLOT_STEP)
    curves = {}
    for algorithm in ALGORITHMS:
        curves[algorithm] = {}
        for control in CONTROLS:
            grid, weights, transition = schedule(algorithm, control, eta)
            maps, noise = modal_maps(algorithm, grid, curvature, eta)
            state_dim = maps.shape[-1]
            initial_mean = np.zeros((len(curvature), state_dim))
            initial_mean[:, 0] = initial_position
            initial_second = initial_mean[..., :, None] * initial_mean[..., None, :]
            if state_dim == 2:
                initial_second[:, 1, 1] = 1
            first = weights[:, None, None] * initial_mean
            second = weights[:, None, None, None] * initial_second
            weighted_noise = weights[:, None, None, None] * noise
            error = []
            for k in range(steps[-1] + 1):
                if k % PLOT_STEP == 0:
                    mean = first[:, :, 0].sum(axis=0)
                    variance = second[:, :, 0, 0].sum(axis=0) - mean**2
                    std_ratio = np.sqrt(curvature * np.maximum(variance, 0))
                    error.append(np.sqrt(np.mean(curvature * mean**2 + (std_ratio - 1)**2)))
                if k < steps[-1]:
                    first = np.einsum("ij,imab,imb->jma", transition, maps, first)
                    next_second = maps @ second @ maps.swapaxes(-1, -2) + weighted_noise
                    second = np.einsum("ij,imab->jmab", transition, next_second)
            curves[algorithm][control] = error
    return {
        "steps": steps.tolist(), "curves": curves, "posterior_mean": posterior_mean.tolist(),
        "precision_eigenvalues": eigenvalues.tolist(), "modal_curvatures": curvature.tolist(),
    }


def iris_logistic_target():
    """Use Fisher's corrected Iris data (UCI doi:10.24432/C56C76, CC BY 4.0)."""
    with IRIS_DATA.open(encoding="ascii") as data_file:
        data = np.loadtxt((line for line in data_file if line.strip()), delimiter=",", dtype=str)
    subset = data[data[:, -1] != "Iris-setosa"]
    features = subset[:, :-1].astype(float)
    labels = (subset[:, -1] == "Iris-virginica").astype(float)
    design = np.column_stack((np.ones(len(features)),
                              (features - features.mean(axis=0)) / features.std(axis=0)))
    prior_variance = IRIS_PRIOR_VARIANCE

    def objective(theta):
        logits = design @ theta
        loss = np.logaddexp(0, (1 - 2 * labels) * logits).sum()
        gradient = (expit(logits) - labels) @ design + theta / prior_variance
        return loss + (theta @ theta) / (2 * prior_variance), gradient

    d = design.shape[1]
    mode = minimize(objective, np.zeros(d), jac=True, method="BFGS", options={"gtol": 1e-9})
    if np.linalg.norm(mode.jac, ord=np.inf) > 1e-7:
        raise ArithmeticError("Iris posterior mode did not converge")
    probabilities = expit(design @ mode.x)
    hessian = (design.T * (probabilities * (1 - probabilities))) @ design
    hessian += np.eye(d) / prior_variance
    # In theta = mode + transform @ z, the Hessian at z=0 is the identity.
    transform = np.linalg.solve(np.linalg.cholesky(hessian).T, np.eye(d))
    transformed_design = design @ transform
    offset = design @ mode.x
    prior_precision = transform.T @ transform / prior_variance
    prior_offset = mode.x @ transform / prior_variance

    def gradient(z):
        residual = expit(np.einsum("bd,nd->bn", z, transformed_design) + offset) - labels
        return (np.einsum("bn,nd->bd", residual, transformed_design)
                + np.einsum("bi,ij->bj", z, prior_precision) + prior_offset)

    def log_density(z):
        logits = np.einsum("bd,nd->bn", z, transformed_design) + offset
        theta = np.einsum("bd,nd->bn", z, transform) + mode.x
        return (-np.logaddexp(0, (1 - 2 * labels) * logits).sum(axis=1)
                - np.square(theta).sum(axis=1) / (2 * prior_variance))

    return d, gradient, log_density


def iris_reference(log_density, d):
    """Estimate posterior moments with two independent scrambled Sobol integrations."""
    first_moments, second_moments, effective_sizes = [], [], []
    df = IRIS_REFERENCE_DF
    for seed in IRIS_REFERENCE_SEEDS:
        uniforms = qmc.Sobol(d=d + 1, scramble=True, seed=seed).random_base2(IRIS_REFERENCE_POWER)
        # A multivariate Student t with scale I and df degrees of freedom.
        scale = np.sqrt(gammaincinv(df / 2, uniforms[:, -1]) / (df / 2))
        z = ndtri(uniforms[:, :-1]) / scale[:, None]
        log_proposal = -(df + d) / 2 * np.log1p(np.square(z).sum(axis=1) / df)
        log_target = np.concatenate([log_density(batch) for batch in np.array_split(z, 16)])
        log_weights = log_target - log_proposal
        weights = np.exp(log_weights - logsumexp(log_weights))
        first_moments.append(np.sum(weights[:, None] * z, axis=0))
        second_moments.append(np.sum(weights[:, None] * np.square(z), axis=0))
        effective_sizes.append(1 / np.square(weights).sum())
    mean = np.mean(first_moments, axis=0)
    sd = np.sqrt(np.mean(second_moments, axis=0) - mean**2)
    independent_sd = np.sqrt(np.array(second_moments) - np.square(first_moments))
    reference_disagreement = np.max(np.abs(
        np.stack((first_moments[0] - first_moments[1], independent_sd[0] - independent_sd[1])) / sd
    ))
    return mean, sd, effective_sizes, reference_disagreement


def iris_trajectories(algorithm, gradient, d, grid, weights, transition, *,
                      eta, budget, groups, chains_per_group, seed, fixed_friction=GAMMA):
    """Run paired full-gradient chains in Laplace coordinates."""
    noise_rng = np.random.default_rng(seed)
    regime_rng = np.random.default_rng(seed + 1)
    chains = groups * chains_per_group
    regime = regime_rng.choice(len(grid), size=chains, p=weights)
    position = np.zeros((chains, d))
    history = np.empty((budget, chains, d))

    if algorithm == "RS-LMC":
        steps = eta * grid
        noise_sd = np.sqrt(2 * steps)
    else:
        coefficients, covariance = kinetic_update_coefficients(algorithm, grid, eta, fixed_friction)
        cholesky = np.linalg.cholesky(covariance)
        velocity = noise_rng.standard_normal(position.shape)

    for k in range(len(history)):
        force = gradient(position)
        if algorithm == "RS-LMC":
            position += -steps[regime, None] * force
            position += noise_sd[regime, None] * noise_rng.standard_normal(position.shape)
        else:
            psi0, psi1, psi2 = coefficients[regime].T[:, :, None]
            innovation = cholesky[regime] @ noise_rng.standard_normal((chains, 2, d))
            position += psi1 * velocity - psi2 * force + innovation[:, 0]
            velocity = psi0 * velocity - psi1 * force + innovation[:, 1]
        history[k] = position
        if len(grid) > 1:
            regime = (regime_rng.random(chains) >= transition[regime, 0]).astype(int)
    return history.reshape(budget, groups, chains_per_group, d)


def iris_moment_errors(history, budgets, reference_mean, reference_sd):
    errors = []
    for budget in budgets:
        retained = history[budget // 4:budget]
        mean = retained.mean(axis=(0, 2))
        sd = np.sqrt(np.square(retained).mean(axis=(0, 2)) - mean**2)
        errors.append(np.sqrt(np.mean(((mean - reference_mean) / reference_sd)**2
                                      + (sd / reference_sd - 1)**2, axis=1)))
    return np.asarray(errors)


def iris_experiment():
    d, gradient, log_density = iris_logistic_target()
    ref_mean, ref_sd, ess, disagreement = iris_reference(log_density, d)
    curves = {}
    for algorithm in ALGORITHMS:
        curves[algorithm] = {}
        for control in CONTROLS:
            print(f"Iris benchmark | {algorithm} | {control}", flush=True)
            eta = STEPSIZES[0]
            grid, weights, transition = schedule(algorithm, control, eta)
            history = iris_trajectories(
                algorithm, gradient, d, grid, weights, transition,
                eta=eta, budget=IRIS_BUDGETS[-1], groups=IRIS_GROUPS,
                chains_per_group=IRIS_CHAINS_PER_GROUP, seed=IRIS_CHAIN_SEED,
            )
            errors = iris_moment_errors(history, IRIS_BUDGETS, ref_mean, ref_sd)
            curves[algorithm][control] = {
                "mean": np.mean(errors, axis=1).tolist(),
                "sd": np.std(errors, axis=1, ddof=1).tolist(),
                "group_errors": errors.tolist(),
            }
    return {
        "steps": IRIS_BUDGETS, "curves": curves, "reference_mean": ref_mean.tolist(),
        "reference_sd": ref_sd.tolist(), "reference_weight_ess": ess,
        "reference_max_standardized_disagreement": disagreement,
    }


def iris_tuning_grid(algorithm):
    """Candidate parameters for the Markov switching sampler."""
    if algorithm == "RS-LMC":
        return [(eta, grid, GAMMA) for eta, grid in product(
            (0.025, 0.05, 0.08, 0.12, 0.18, 0.26), IRIS_BETA_GRIDS
        )]
    frictions = (0.65, 1.1, 2.075)
    if algorithm == "RS-KLMC":
        return list(product((0.04, 0.08, 0.13, 0.20, 0.30, 0.45), IRIS_BETA_GRIDS, frictions))
    relative_grids = (tuple(FRICTION / (WEIGHTS @ FRICTION)), (0.35, (1 - 0.25 * 0.35) / 0.75))
    return [(eta, tuple(mean * np.array(grid)), GAMMA) for eta, grid, mean in product(
        (0.05, 0.10, 0.18, 0.28, 0.42), relative_grids, frictions
    )]


def iris_tuning_experiment(refine_lmc=False):
    d, gradient, log_density = iris_logistic_target()
    reference_mean, reference_sd, _, _ = iris_reference(log_density, d)
    budgets = (1600, 3200, IRIS_TUNING_BUDGET)
    shortlist_size = 6
    algorithms = ALGORITHMS
    switching_scales = IRIS_SWITCHING_SCALES
    screen_budget = IRIS_SCREEN_BUDGET
    screen_seed, pilot_seed, evaluation_seed = IRIS_SCREEN_SEED, IRIS_PILOT_SEED, IRIS_EVALUATION_SEED
    screen_groups, screen_chains = 2, 8
    pilot_groups, pilot_chains = 6, IRIS_TUNING_CHAINS_PER_GROUP
    comparisons = len(ALGORITHMS) + 1  # Three broad comparisons and the LMC refinement.
    if refine_lmc:
        algorithms = ("RS-LMC",)
        switching_scales = (0.003, 0.01, 0.03, 0.07, 0.17, 0.32)
        screen_budget = IRIS_TUNING_BUDGET
        screen_seed, pilot_seed, evaluation_seed = 4101, 5333, 6451
        screen_groups = 4
        pilot_groups = 8
        shortlist_size = 8
    critical = t.ppf(1 - 0.05 / (2 * comparisons), df=IRIS_EVALUATION_GROUPS - 1)
    results = {}

    def trial(algorithm, config, weights, transition, seed, groups, chains_per_group, checkpoints):
        eta, grid, fixed_friction = config
        history = iris_trajectories(
            algorithm, gradient, d, np.array(grid), weights, transition,
            eta=eta, budget=checkpoints[-1], groups=groups, chains_per_group=chains_per_group,
            seed=seed, fixed_friction=fixed_friction,
        )
        if not np.isfinite(history).all() or np.abs(history).max() > 1e6:
            return None
        return iris_moment_errors(history, checkpoints, reference_mean, reference_sd)

    def search(algorithm, seed, groups, chains, budget, candidates):
        scores = []
        for config, scale in candidates:
            transition = np.eye(len(WEIGHTS)) + scale * Q
            errors = trial(algorithm, config, WEIGHTS, transition, seed, groups, chains, (budget,))
            scores.append({"config": config, "scale": scale,
                           "score": None if errors is None else float(errors.mean())})
        return sorted(scores, key=lambda row: np.inf if row["score"] is None else row["score"])

    for algorithm in algorithms:
        configurations = iris_tuning_grid(algorithm)
        if refine_lmc:
            # Resolve the stepsizes near the coarse LMC optima at the final budget.
            configurations = [(eta, grid, GAMMA) for eta, grid in product(
                (0.035, 0.0425, 0.05, 0.0575, 0.065, 0.08), ((1.15, 1.55), IRIS_BETA_GRIDS[0])
            )]
        screen_count = len(configurations) * len(switching_scales)
        print(f"Iris tuning | {algorithm} | screening {screen_count} Markov settings", flush=True)
        screen = search(
            algorithm, screen_seed, screen_groups, screen_chains, screen_budget,
            product(configurations, switching_scales),
        )
        shortlist = [(row["config"], row["scale"]) for row in screen[:shortlist_size]
                     if row["score"] is not None]
        pilot = search(
            algorithm, pilot_seed, pilot_groups, pilot_chains, IRIS_TUNING_BUDGET, shortlist,
        )
        if not pilot or pilot[0]["score"] is None:
            raise ArithmeticError(f"The Iris {algorithm} pilot found no stable Markov setting")
        switching = pilot[0]
        print(f"Iris tuning | {algorithm} | selected Markov setting: {switching}", flush=True)

        regimes = {
            "switching": (WEIGHTS, np.eye(len(WEIGHTS)) + switching["scale"] * Q),
            "uniform_iid": uniform_iid_regimes(len(switching["config"][1])),
        }
        errors_by_arm = {}
        for name, (weights, transition) in regimes.items():
            errors_by_arm[name] = trial(
                algorithm, switching["config"], weights, transition, evaluation_seed,
                IRIS_EVALUATION_GROUPS, IRIS_TUNING_CHAINS_PER_GROUP, budgets,
            )
            if errors_by_arm[name] is None:
                raise ArithmeticError(f"The Iris {algorithm} {name} evaluation became unstable")
        delta = errors_by_arm["switching"][-1] - errors_by_arm["uniform_iid"][-1]
        mean = float(delta.mean())
        margin = float(critical * delta.std(ddof=1) / np.sqrt(len(delta)))
        results[algorithm] = {
            "screen": {"switching": screen}, "pilot": {"switching": pilot},
            "evaluation_arms": {
                name: {"config": switching["config"], "initial_weights": weights.tolist(),
                       "transition": transition.tolist()}
                for name, (weights, transition) in regimes.items()
            },
            "evaluation_group_errors": {name: values.tolist() for name, values in errors_by_arm.items()},
            "terminal_paired_differences": {
                "uniform_iid": {"mean": mean, "interval": [mean - margin, mean + margin]}
            },
        }
    return {
        "evaluation_budgets": budgets, "screen_budget": screen_budget,
        "screen_seed": screen_seed, "screen_groups": screen_groups, "screen_chains": screen_chains,
        "pilot_seed": pilot_seed, "pilot_groups": pilot_groups, "pilot_chains": pilot_chains,
        "evaluation_seed": evaluation_seed, "evaluation_groups": IRIS_EVALUATION_GROUPS,
        "evaluation_chains_per_group": IRIS_TUNING_CHAINS_PER_GROUP,
        "config_fields": ["base_stepsize", "regime_grid", "fixed_friction"],
        "confidence_level_per_comparison": 1 - 0.05 / comparisons, "results": results,
    }


def spectral_factors():
    eta = STEPSIZES[0]
    rows = []
    for algorithm in ALGORITHMS[:2]:
        diagonal = 1 - eta * BETA if algorithm == "RS-LMC" else np.exp(-eta * BETA / GAMMA)
        for control in CONTROLS[:len(SPEEDS)]:
            _, weights, transition = schedule(algorithm, control, eta)
            values, vectors = np.linalg.eig(diagonal[:, None] * transition)
            index = np.argmax(np.abs(values))
            vector = vectors[:, index] / vectors[0, index]
            rows.append([algorithm, control, float(values[index]), float(weights @ vector / vector.min())])
        rows.append([algorithm, UNIFORM_IID, float(diagonal.mean()), 1.0])
    return rows


def theorem_checks():
    m, smoothness, decay = 1.0, 2.0, 0.1
    metric = np.array([[1, 0.5], [0.5, 2.5]])
    residuals = []
    for friction in FRICTION:
        for curvature in (m, smoothness):
            drift = np.array([[-friction, -curvature], [1, 0]])
            residual = drift.T @ metric + metric @ drift + 2 * decay * metric
            residuals.append(np.linalg.eigvalsh(residual)[-1])
    cv = np.sqrt(np.linalg.inv(metric)[0, 0])
    local_error = 2 * smoothness / 3 * np.sqrt(np.linalg.eigvalsh(metric)[-1])
    beta_max = BETA.max()
    bounds = [
        min(2 / (beta_max * (m + smoothness)), 1 / (2 * m * beta_max)),
        min(m / (4 * GAMMA * smoothness * beta_max),
            m * GAMMA / ((m**2 + 1.5 * smoothness * GAMMA**2) * beta_max),
            GAMMA / (m * beta_max)),
        min(1, 1 / decay, decay / (decay**2 + 2 * local_error * cv)),
    ]
    cfl = max(STEPSIZES) * max(SPEEDS) * (-np.diag(Q)).max()
    if max(residuals) >= 0 or max(STEPSIZES) > min(bounds) or cfl > 1:
        raise ValueError("The theorem checks failed for the benchmark parameters")
    return {"stepsize_bounds": bounds, "max_contraction_residual": max(residuals), "max_eta_c_q": cfl}


def save_figure(figure, filename):
    figure.savefig(filename, metadata={"CreationDate": None})
    plt.close(figure)


def plot_curves(steps, curves, ylabel, shown_steps, with_bands=False, log_budget=False, y_ticks=()):
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.4), sharex=True, sharey=True)
    for axis, algorithm in zip(axes, ALGORITHMS):
        for control, (color, linestyle) in zip(CONTROLS, STYLES):
            data = curves[algorithm][control]
            values = np.asarray(data["mean"] if with_bands else data)
            axis.semilogy(steps, values, color=color, linestyle=linestyle, label=control, lw=1.6)
            if with_bands and data["sd"] is not None:
                spread = np.asarray(data["sd"])
                axis.fill_between(steps, values - spread, values + spread, color=color, alpha=0.16)
        axis.set_title(algorithm)
        axis.grid(alpha=0.25)
        if log_budget:
            axis.set_xscale("log", base=2)
            axis.set_xlim(steps[0], shown_steps)
            ticks = steps[::2]
            axis.set_xticks(ticks, labels=[f"{budget:,}" for budget in ticks])
        else:
            axis.set_xlim(0, shown_steps)
            axis.set_xticks(np.linspace(0, shown_steps, 5, dtype=int))
    if y_ticks:
        axes[0].set_yticks(y_ticks, labels=[f"{error:g}" for error in y_ticks])
    axes[0].set_ylabel(ylabel, fontsize=11)
    axes[1].set_xlabel("Full-gradient evaluations per trajectory", fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(CONTROLS), frameon=False)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    return fig


def plot_bias(gaussian):
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.4), sharex=True, sharey=True)
    for axis, algorithm in zip(axes, ALGORITHMS):
        for control, (color, linestyle) in zip(CONTROLS, STYLES):
            axis.loglog(
                gaussian["stepsizes"], gaussian["terminal"][algorithm][control],
                color=color, linestyle=linestyle, marker="o", lw=1.6, ms=3.5, label=control,
            )
        axis.set_title(algorithm)
        axis.grid(alpha=0.25)
        axis.set_xticks([0.005, 0.01, 0.02], labels=["0.005", "0.01", "0.02"])
        axis.minorticks_off()
    ticks = [0.0005, 0.001, 0.002, 0.004, 0.008]
    axes[0].set_yticks(ticks, labels=[f"{tick:g}" for tick in ticks])
    axes[0].set_ylabel(r"Terminal position $\mathcal{W}_2$", fontsize=11)
    axes[1].set_xlabel(r"Base stepsize $\eta$", fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(CONTROLS), frameon=False)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    return fig


def write_frs_bias_rows(directory, gaussian):
    line_break = r" \\" + "\n"
    rows = (
        (f"${eta:g}$", f"${terminal:.8f}$", f"${longer:.8f}$", f"${constant:.8f}$")
        for eta, terminal, longer, (_, constant) in zip(
            gaussian["stepsizes"], gaussian["terminal"]["FRS-KLMC"]["c=1"],
            gaussian["frs_longer_horizon"], gaussian["frs_constant_stationary"],
        )
    )
    (directory / "gaussian_frs_bias_rows.tex").write_text(
        "% Generated by run_paper_experiments.py.\n"
        + "".join(" & ".join(row) + line_break for row in rows),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help="Write outputs here. The default separates figures and numerical results.")
    parser.add_argument("--iris-tuning", nargs="?", const="broad", choices=("broad", "refine-lmc"),
                        help="Tune Markov schedules, then evaluate against uniform i.i.d.")
    args = parser.parse_args()
    figures_directory = args.output_dir
    results_directory = (DEFAULT_OUTPUT.with_name("results")
                         if figures_directory.resolve() == DEFAULT_OUTPUT else figures_directory)
    results_directory.mkdir(parents=True, exist_ok=True)
    if args.iris_tuning:
        refine_lmc = args.iris_tuning == "refine-lmc"
        tuning = iris_tuning_experiment(refine_lmc)
        name = "iris_lmc_refinement_results.json" if refine_lmc else "iris_tuning_results.json"
        results_path = results_directory / name
        results_path.write_text(json.dumps(tuning, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Wrote Iris tuning results to {results_path}")
        return
    checks = theorem_checks()
    spectral = spectral_factors()
    gaussian = gaussian_experiment()
    regression = regression_experiment()
    iris = iris_experiment()
    if max(regression["modal_curvatures"]) > 2:
        raise ValueError("The regression target lies outside the checked curvature interval")
    figures_directory.mkdir(parents=True, exist_ok=True)
    with PdfPages(figures_directory / "gaussian_benchmark.pdf", metadata={"CreationDate": None}) as pdf:
        convergence = plot_curves(
            gaussian["steps"], gaussian["curves"], r"Position $\mathcal{W}_2$",
            shown_steps=400, with_bands=True,
        )
        for figure in (convergence, plot_bias(gaussian)):
            pdf.savefig(figure)
            plt.close(figure)
    save_figure(
        plot_curves(regression["steps"], regression["curves"], "Posterior moment error", shown_steps=800),
        figures_directory / "linear_posterior_moments.pdf",
    )
    save_figure(
        plot_curves(
            iris["steps"], iris["curves"], "Posterior moment error", shown_steps=iris["steps"][-1],
            with_bands=True, log_budget=True, y_ticks=(0.03, 0.05, 0.1, 0.2, 0.4),
        ),
        figures_directory / "iris_posterior_moments.pdf",
    )
    write_frs_bias_rows(results_directory, gaussian)
    (results_directory / "experiment_results.json").write_text(
        json.dumps({"gaussian": gaussian, "linear_regression": regression, "iris_logistic": iris,
                    "spectral": spectral, "theorem_checks": checks}, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote paper figures to {figures_directory} and numerical results to {results_directory}")


if __name__ == "__main__":
    main()
