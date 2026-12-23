"""Leave-one-out prediction, held-out SHAP values and two tests of whether to believe them."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor


def forest(seed: int = 0, trees: int = 200) -> RandomForestRegressor:
    return RandomForestRegressor(trees, max_features=1 / 3, min_samples_leaf=2, random_state=seed, n_jobs=1)


def leave_one_out(x: pd.DataFrame, y: np.ndarray, seed: int = 0, trees: int = 200) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each university is predicted and explained by a model that never saw it."""
    prediction, base, values = np.empty(len(y)), np.empty(len(y)), np.empty(x.shape)
    matrix = x.to_numpy(float)
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        model = forest(seed, trees).fit(matrix[keep], y[keep])
        explainer = shap.TreeExplainer(model)
        prediction[i] = model.predict(matrix[[i]])[0]
        values[i] = explainer.shap_values(matrix[[i]])[0]
        base[i] = np.ravel(explainer.expected_value)[0]
    return prediction, base, values


def scores(y: np.ndarray, prediction: np.ndarray) -> dict:
    return {"mae": float(np.abs(y - prediction).mean()), "spearman": float(spearmanr(y, prediction)[0])}


def mean_baseline_mae(y: np.ndarray) -> float:
    """Error of always guessing the average rank of the other universities."""
    return float(np.abs(y - (y.sum() - y) / (len(y) - 1)).mean())


def _shuffled_run(args) -> tuple[float, np.ndarray]:
    x, y, seed = args
    y = np.random.default_rng(seed).permutation(y)
    prediction, _, values = leave_one_out(x, y, seed, trees=100)
    return scores(y, prediction)["spearman"], np.abs(values).mean(axis=0)


def permutation_test(x: pd.DataFrame, y: np.ndarray, runs: int = 200, workers: int = 8) -> dict:
    """Repeat everything with shuffled ranks. Real findings must beat what luck produces."""
    prediction, _, values = leave_one_out(x, y, trees=100)
    actual_score, actual = scores(y, prediction)["spearman"], np.abs(values).mean(axis=0)
    with ProcessPoolExecutor(workers) as pool:
        null = list(pool.map(_shuffled_run, [(x, y, seed) for seed in range(1, runs + 1)], chunksize=5))
    null_scores, null_shap = np.array([n[0] for n in null]), np.array([n[1] for n in null])
    return {"model_p": (1 + (null_scores >= actual_score).sum()) / (runs + 1),
            "feature_p": pd.Series((1 + (null_shap >= actual).sum(axis=0)) / (runs + 1), index=x.columns),
            # the largest value of each run: allows for looking at many features at once
            "feature_p_corrected": pd.Series((1 + (null_shap.max(axis=1)[:, None] >= actual).sum(axis=0)) / (runs + 1), index=x.columns)}


def _bootstrap_run(args) -> np.ndarray:
    x, y, seed, top = args
    rows = np.random.default_rng(seed).integers(0, len(y), len(y))
    model = forest(seed, trees=100).fit(x.to_numpy(float)[rows], y[rows])
    importance = np.abs(shap.TreeExplainer(model).shap_values(x.to_numpy(float))).mean(axis=0)
    return np.isin(np.arange(x.shape[1]), np.argsort(importance)[-top:])


def top_k_stability(x: pd.DataFrame, y: np.ndarray, top: int = 5, runs: int = 200, workers: int = 8) -> pd.Series:
    """Share of resampled datasets in which a feature reaches the SHAP top `top`."""
    with ProcessPoolExecutor(workers) as pool:
        hits = list(pool.map(_bootstrap_run, [(x, y, seed, top) for seed in range(runs)], chunksize=10))
    return pd.Series(np.mean(hits, axis=0), index=x.columns)
