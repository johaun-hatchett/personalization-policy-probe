"""Personalization study (Learning Context Matters): policy loaders + re-exports used by the notebooks.

Directory convention (shared across studies):

- ``outputs/`` — generated study inputs (profiles, characteristics, contexts)
- ``runs/`` — LLM policy / trial caches (``baseline.npz``, ``targeted.npz``, …)
- ``results/`` — derived analysis caches (not raw LLM counts)
- ``figures/`` — exported plots
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from lcv.data.loaders import load_instructional_strategies
from lcv.estimate.tensor import CountTensor, PolicyTensor, all_observed
from lcv.stats.annotations import load_expert_annotations

STUDY_DIR = Path(__file__).resolve().parents[1]
TAG = "single-learner"


def sample_unique_subsets(population_size: int, subset_size: int, k: int = 1, random_seed=None):
    """Draw ``k`` distinct ``subset_size``-subsets of ``range(population_size)`` (moved from ``lcv.utils``)."""
    import random

    if random_seed is not None:
        random.seed(random_seed)
    samples = []
    while len(samples) < k:
        sample = set(random.sample(range(population_size), subset_size))
        if sample not in samples:
            samples.append(sample)
    return samples
DEFAULT_MODEL = "gpt-5.2-instant"


def study_dir() -> Path:
    return STUDY_DIR


def read_data(path: Path | str, *, lines: bool = False) -> Any:
    path = Path(path)
    if lines:
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return json.loads(path.read_text())


def load_policy(path: Path | str) -> CountTensor:
    data = np.load(Path(path), allow_pickle=True)
    counts = np.asarray(data["counts"])
    support = np.asarray(data["support"])
    if "observed" in data.files:
        observed = np.asarray(data["observed"])
    else:
        observed = all_observed(counts.shape[:-1])
    return CountTensor(counts=counts, support=support, observed=observed)


def save_policy(path: Path | str, policy: CountTensor) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        counts=policy.counts,
        support=policy.support,
        observed=policy.observed,
    )


def load_baseline_targeted(
    *,
    model: str | None = None,
    runs_root: Path | None = None,
) -> dict[str, Any]:
    """Load baseline + targeted count tensors from ``runs/``.

    Prefer ``runs/intervention/<model>/`` when ``model`` is set; otherwise the
    study-level summary tensors ``runs/baseline.npz`` and ``runs/targeted.npz``.
    """
    if model is not None:
        runs_root = runs_root or STUDY_DIR / "runs" / "intervention" / model
    else:
        runs_root = runs_root or STUDY_DIR / "runs"
    baseline = load_policy(runs_root / "baseline.npz")
    targeted = load_policy(runs_root / "targeted.npz")
    return {
        "baseline": baseline,
        "targeted": targeted,
        "strategies": list(baseline.support),
        "tag": TAG,
        "model": model,
        "runs_root": runs_root,
        "asset_dir": STUDY_DIR / "figures",
        "cache_dir": STUDY_DIR / "results",
    }


def load_ablation_policies(model: str) -> dict[str, Any]:
    """Load baseline + labeled ablation count tensors for one model under ``runs/ablation/``."""
    root = STUDY_DIR / "runs" / "ablation" / model
    baseline = load_policy(root / "baseline.npz")
    data = np.load(root / "ablations.npz", allow_pickle=True)
    labels = [str(x) for x in np.asarray(data["labels"])]
    counts = np.asarray(data["counts"])
    support = np.asarray(data["support"])
    ablations = {
        label: CountTensor(
            counts=counts[i],
            support=support,
            observed=all_observed(()),
        )
        for i, label in enumerate(labels)
    }
    return {
        "baseline": baseline,
        "ablations": ablations,
        "labels": labels,
        "strategies": list(support),
        "model": model,
        "runs_root": root,
        "asset_dir": STUDY_DIR / "figures",
        "cache_dir": STUDY_DIR / "results",
    }


def policy_as_series(policy: CountTensor | PolicyTensor) -> "pd.Series":
    """Series view keyed by strategy name (for legacy notebook helpers)."""
    import pandas as pd

    values = np.asarray(policy)
    if values.ndim != 1:
        raise ValueError(f"expected 1-D policy values, got shape {values.shape}")
    return pd.Series(values, index=[str(s) for s in policy.support])


__all__ = [
    "TAG",
    "DEFAULT_MODEL",
    "STUDY_DIR",
    "study_dir",
    "read_data",
    "sample_unique_subsets",
    "load_expert_annotations",
    "load_policy",
    "save_policy",
    "load_baseline_targeted",
    "load_ablation_policies",
    "policy_as_series",
    "CountTensor",
    "PolicyTensor",
    "load_instructional_strategies",
]
