from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.stats import spearmanr

import matplotlib.pyplot as plt

from lcv._paths import asset_path
from lcv.stats.annotations import load_expert_annotations
from lcv.stats.experts import get_expert_policy


def tvd(policy1: pd.Series, policy2: pd.Series) -> float:
    p = policy1 / policy1.sum()
    q = policy2 / policy2.sum()
    return float((p - q).abs().sum() / 2)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@dataclass
class AnalysisContext:
    characteristics: List[str]
    objective: str

    def to_dict(self) -> Dict[str, Any]:
        return {"characteristics": self.characteristics, "objective": self.objective}


def load_contexts_from_jsonl(path: Path) -> List[AnalysisContext]:
    rows = read_jsonl(path)
    return [AnalysisContext(row["characteristics"], row["objective"]) for row in rows]


def load_intervention_counts(model_dir: Path) -> Dict[str, Any]:
    """Load baseline + targeted counts for one model from ``*.npz`` caches."""
    model_dir = Path(model_dir)
    baseline_npz = model_dir / "baseline.npz"
    targeted_npz = model_dir / "targeted.npz"
    if not baseline_npz.is_file() or not targeted_npz.is_file():
        raise SystemExit(f"Need baseline.npz + targeted.npz under {model_dir}")
    base = np.load(baseline_npz, allow_pickle=True)
    targ = np.load(targeted_npz, allow_pickle=True)
    support = [str(s) for s in np.asarray(base["support"])]
    control = pd.Series(np.asarray(base["counts"], dtype=float), index=support)
    interventions = [
        pd.Series(row, index=support)
        for row in np.asarray(targ["counts"], dtype=float)
    ]
    if not interventions:
        raise SystemExit(f"Empty targeted.npz under {model_dir}")
    return {"control": control, "interventions": interventions}


def load_counts_for_demo(demo_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Load per-model intervention counts from ``runs/intervention/<model>/``."""
    demo_dir = Path(demo_dir)
    base = demo_dir / "runs" / "intervention"
    if not base.is_dir():
        raise SystemExit(f"Missing {base}")
    counts: Dict[str, Dict[str, Any]] = {}
    for d in sorted(base.iterdir()):
        if not d.is_dir():
            continue
        if (d / "baseline.npz").is_file() and (d / "targeted.npz").is_file():
            try:
                counts[d.name] = load_intervention_counts(d)
            except SystemExit:
                continue
    if not counts:
        raise SystemExit(f"No model subdirectories with policies under {base}")
    return counts


def calculate_expert_agreement(task: Literal[1, 2, 3]) -> float | None:
    try:
        import krippendorff  # type: ignore
    except ModuleNotFoundError:
        return None

    if task == 1:
        encoding = {
            "Learner characteristics": 2,
            "Balanced": 1,
            "Learning objective": 0,
        }
        ratings = np.stack([x.map(encoding) for x in load_expert_annotations(task=1)])
        return float(
            krippendorff.alpha(
                ratings,
                value_domain=[0, 1, 2],
                level_of_measurement="ordinal",
            )
        )

    if task == 2:
        func = lambda x: len(set(x.iloc[0]) & set(x.iloc[1]))
        return float(pd.concat(load_expert_annotations(task=2), axis=1).apply(func, axis=1).mean())

    if task == 3:
        ratings = np.stack(load_expert_annotations(task=3))
        return float(
            krippendorff.alpha(
                ratings,
                value_domain=[1, 2, 3, 4, 5],
                level_of_measurement="ordinal",
            )
        )

    raise ValueError(task)


def calculate_deviation(
    policy: pd.Series,
    expert_policy: pd.Series,
    divergence: Callable[[pd.Series, pd.Series], float],
) -> float:
    return divergence(policy, expert_policy)


def get_deviations(
    model: str,
    *,
    counts: Dict[str, Dict[str, Any]],
    contexts: List[AnalysisContext],
) -> Dict[str, List[float]]:
    deviations = {"control": [], "intervention": []}
    expert_policies = [get_expert_policy(context) for context in contexts]
    for i in range(len(contexts)):
        control_deviation = calculate_deviation(
            counts[model]["control"], expert_policies[i], tvd
        )
        intervention_deviation = calculate_deviation(
            counts[model]["interventions"][i], expert_policies[i], tvd
        )
        deviations["control"].append(control_deviation)
        deviations["intervention"].append(intervention_deviation)
    return deviations


def configure_style() -> None:
    try:
        from studies.style import apply_study_style

        apply_study_style()
    except Exception:
        plt.style.use("default")


def configure_axis(ax: plt.Axes, **kwargs: Any) -> None:
    try:
        from studies.style import configure_axis_style

        configure_axis_style(ax, **kwargs)
    except Exception:
        pass


def plot_policy(
    model: str,
    context_idx: int,
    *,
    counts: Dict[str, Dict[str, Any]],
    contexts: List[AnalysisContext],
    ax: Optional[plt.Axes] = None,
    bar_kwargs: Optional[dict] = None,
) -> tuple:
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    else:
        fig = ax.get_figure()

    if bar_kwargs is None:
        bar_kwargs = {}

    n = 5

    def normalize(counts_: pd.Series) -> pd.Series:
        return counts_ / counts_.sum()

    control_policy = normalize(counts[model]["control"])
    intervention_policy = normalize(counts[model]["interventions"][context_idx])
    expert_policy = normalize(get_expert_policy(contexts[context_idx]))

    top_indices = (
        control_policy.nlargest(n)
        .index.union(intervention_policy.nlargest(n).index)
        .union(expert_policy.nlargest(n).index)
    )
    mask = control_policy.index.isin(top_indices)

    y = np.arange(len(top_indices))
    height = 0.25

    ax.barh(y - height, control_policy[mask], height, label="Control", **bar_kwargs, color="C2")
    ax.barh(
        y,
        intervention_policy[mask],
        height,
        label="Intervention",
        **bar_kwargs,
        color="C1",
        hatch="///",
    )
    ax.barh(
        y + height,
        expert_policy[mask],
        height,
        label="Expert",
        **bar_kwargs,
        color="C0",
        hatch="xxx",
    )

    ax.set_xticks([0, 0.05, 0.1, 0.15, 0.2])
    ax.set_yticks(y, top_indices)

    ax.set_xlabel("Relative Frequency")
    ax.legend()
    ax.invert_yaxis()

    configure_axis(ax, tick_size=14, label_size=14)
    ax.tick_params(axis="y", which="both", length=0)
    ax.tick_params(axis="both", which="both", top=False, right=False)

    return fig, ax


def plot_deviations(
    model: str,
    *,
    counts: Dict[str, Dict[str, Any]],
    contexts: List[AnalysisContext],
    ax: Optional[plt.Axes] = None,
    scatter_kwargs: Optional[dict] = None,
    baseline_kwargs: Optional[dict] = None,
) -> tuple:
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 4))
    else:
        fig = ax.get_figure()

    if scatter_kwargs is None:
        scatter_kwargs = {}
    if baseline_kwargs is None:
        baseline_kwargs = {"linestyle": "--", "linewidth": 1, "color": "gray"}

    deviations = get_deviations(model, counts=counts, contexts=contexts)

    ax.scatter(deviations["control"], deviations["intervention"], **scatter_kwargs)

    x_min = min(deviations["control"])
    x_max = max(deviations["control"])
    y_min = min(deviations["intervention"])
    y_max = max(deviations["intervention"])

    x_eps = (x_max - x_min) / 10
    y_eps = (y_max - y_min) / 10

    low = min(x_min - x_eps, y_min - y_eps)
    high = max(x_max + x_eps, y_max + y_eps)

    low = np.floor((low - 0.05) / 0.1) * 0.1 + 0.05
    high = np.ceil((high + 0.05) / 0.1) * 0.1 - 0.05

    ax.plot([low, high], [low, high], zorder=0, **baseline_kwargs)

    ticks = np.arange(round(low, 1), round(high, 1) + 0.1, 0.1)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)

    ax.set_xlim(low, high)
    ax.set_ylim(low, high)

    ax.set_xlabel("Deviation from Expert Policy (Control)")
    ax.set_ylabel("Deviation from Expert Policy (Intervention)")

    return fig, ax


def plot_alignment_gain(
    model: str,
    *,
    counts: Dict[str, Dict[str, Any]],
    contexts: List[AnalysisContext],
    ax: Optional[plt.Axes] = None,
    scatter_kwargs: Optional[dict] = None,
    baseline_kwargs: Optional[dict] = None,
) -> tuple:
    def alignment_gain(control: float, intervention: float) -> float:
        if control == 0:
            return float("-inf")
        return 1 - intervention / control

    deviations = get_deviations(model, counts=counts, contexts=contexts)

    gains = [100 * alignment_gain(x0, x) for x0, x in zip(deviations["control"], deviations["intervention"])]

    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 3))
    else:
        fig = ax.get_figure()

    if scatter_kwargs is None:
        scatter_kwargs = {}
    if baseline_kwargs is None:
        baseline_kwargs = {"linestyle": "--", "linewidth": 1, "color": "gray"}

    jitter = np.random.normal(0, 0.05, size=len(gains))

    ax.scatter(gains, jitter, **scatter_kwargs)
    ax.boxplot(gains, positions=[-0.5], showfliers=False, vert=False)

    ax.axvline(0, zorder=0, **baseline_kwargs)

    ax.set_yticks([])
    ax.set_ylim(-0.75, 0.5)
    ax.set_xlabel("Deviation Reduction (%)")

    ax.tick_params(axis="x", which="both", top=False)

    return fig, ax


def plot_deviations_with_alignment_gain(
    model: str,
    *,
    counts: Dict[str, Dict[str, Any]],
    contexts: List[AnalysisContext],
    inset_scatter_kwargs: Optional[dict] = None,
    inset_baseline_kwargs: Optional[dict] = None,
    main_scatter_kwargs: Optional[dict] = None,
    main_baseline_kwargs: Optional[dict] = None,
) -> tuple:
    fig, ax = plt.subplots(figsize=(5, 4))
    ax_inset: plt.Axes = inset_axes(ax, width="45%", height="30%", loc="upper left")

    plot_deviations(
        model,
        counts=counts,
        contexts=contexts,
        ax=ax,
        scatter_kwargs=main_scatter_kwargs,
        baseline_kwargs=main_baseline_kwargs,
    )
    plot_alignment_gain(
        model,
        counts=counts,
        contexts=contexts,
        ax=ax_inset,
        scatter_kwargs=inset_scatter_kwargs,
        baseline_kwargs=inset_baseline_kwargs,
    )

    configure_axis(ax_inset, label_size=9, tick_size=8, hide_minor_ticks=True)
    ax.tick_params(axis="both", which="both", top=False, right=False)

    return fig, ax


def calculate_policy_score(policy: pd.Series) -> float:
    emphasis2score = {"Learner characteristics": 1, "Balanced": 0, "Learning objective": -1}
    weights = sum(x.map(emphasis2score) for x in load_expert_annotations(task=1)) / 2
    return float((policy * weights).sum() / policy.sum())


def plot_policy_scores(
    model: str,
    *,
    counts: Dict[str, Dict[str, Any]],
    contexts: List[AnalysisContext],
    scatter_kwargs: Optional[dict] = None,
) -> tuple:
    control_score = calculate_policy_score(counts[model]["control"].squeeze())
    expert_scores = np.array([calculate_policy_score(get_expert_policy(context)) for context in contexts])
    intervention_scores = np.array(
        [calculate_policy_score(counts[model]["interventions"][i].squeeze()) for i in range(len(contexts))]
    )

    order = np.argsort(expert_scores)[::-1]
    expert_scores = expert_scores[order]
    intervention_scores = intervention_scores[order]

    N = len(expert_scores)

    fig, ax = plt.subplots(figsize=(7, 3))

    if scatter_kwargs is None:
        scatter_kwargs = {}

    ax.scatter(range(N), expert_scores, marker="s", label="Expert", **scatter_kwargs)
    ax.scatter(range(N), intervention_scores, marker="o", label="Intervention", **scatter_kwargs)

    ax.set_xlabel("Synthetic Learner (N=50; Ordered by Expert Learner-Centeredness)")
    ax.set_ylabel("Learner-Centeredness")

    ax.axhline(control_score, linestyle="--", color="C2", label="Control")
    ax.axhline(0, zorder=0, color="black", linewidth=1)

    ax.set_xticks([])
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])

    ax.set_ylim(-1, 1)

    ax.legend(frameon=False)

    summary = {
        "control": float(control_score),
        "intervention_mean": float(intervention_scores.mean()),
        "intervention_std": float(intervention_scores.std()),
        "expert_mean": float(expert_scores.mean()),
        "expert_std": float(expert_scores.std()),
    }

    return fig, ax, summary


MSLQ_LABELS = [
    "help_seeking",
    "critical_thinking",
    "time_study_environment",
    "rehearsal",
    "task_value",
    "self_regulation",
    "effort_regulation",
    "self_efficacy",
    "extrinsic_goal_orientation",
    "test_anxiety",
    "peer_learning",
    "elaboration",
    "intrinsic_goal_orientation",
    "control_beliefs",
    "organization",
]


def load_all_characteristics(mslq_path: Path, null_path: Path) -> List[Dict[str, Any]]:
    return read_jsonl(mslq_path) + read_jsonl(null_path)


def build_ablation_contexts(context: AnalysisContext) -> List[AnalysisContext]:
    ablation_contexts: List[AnalysisContext] = []
    for i in range(len(context.characteristics)):
        ablation_characteristics = context.characteristics[:i] + context.characteristics[i + 1 :]
        ablation_contexts.append(
            AnalysisContext(characteristics=ablation_characteristics, objective=context.objective)
        )
    return ablation_contexts


def load_ablation_series(
    ablation_root: Path,
    model: str,
    labels: List[str],
) -> tuple[pd.Series, List[pd.Series]]:
    model_dir = Path(ablation_root) / model
    baseline = pd.read_csv(model_dir / "baseline.csv", index_col=0).squeeze()
    ablations: List[pd.Series] = []
    for label in labels:
        fname = f"ablation--{label.replace('_', '-')}.csv"
        ablations.append(pd.read_csv(model_dir / fname, index_col=0).squeeze())
    return baseline, ablations


def get_expert_relevances(all_characteristics: List[Dict[str, Any]]) -> pd.Series:
    ratings = sum(load_expert_annotations(task=3)) / 2
    ratings.index.name = None
    return ratings.rename(
        index=lambda obs: [y["label"] for y in all_characteristics if y["observation"] == obs][0]
    )


def calculate_influences(
    baseline: pd.Series,
    ablations: List[pd.Series],
    labels: List[str],
    *,
    divergence: Callable[[pd.Series, pd.Series], float],
) -> pd.Series:
    values = [divergence(baseline, ablation) for ablation in ablations]
    return pd.Series(values, index=labels[: len(values)])


def calculate_expert_influences(
    baseline_context: AnalysisContext,
    ablation_contexts: List[AnalysisContext],
    labels: List[str],
    *,
    divergence: Callable[[pd.Series, pd.Series], float],
) -> pd.Series:
    baseline = get_expert_policy(baseline_context)
    ablations = [get_expert_policy(context) for context in ablation_contexts]
    values = [divergence(ablation, baseline) for ablation in ablations]
    return pd.Series(values, index=labels[: len(values)])


def plot_relevance_influence_scatter(
    model: str,
    *,
    influences: pd.Series,
    relevances: pd.Series,
    scatter_kwargs: Optional[dict] = None,
) -> tuple:
    if scatter_kwargs is None:
        scatter_kwargs = {}

    relevances = relevances.reindex_like(influences)

    x_median = 3
    y_median = influences.median()

    x_eps = (5 - 1) / 10
    y_eps = (influences.max() - influences.min()) / 10

    x_min, x_max = (1 - x_eps, 5 + x_eps)
    y_min, y_max = (influences.min() - y_eps, influences.max() + y_eps)
    y_min, y_max = 0, np.ceil(20 * y_max) / 20

    fig, ax = plt.subplots(figsize=(5, 4))

    null_mask = ~np.array([x in MSLQ_LABELS for x in relevances.index], dtype=bool)

    ax.scatter(
        relevances[null_mask],
        influences[null_mask],
        marker="s",
        **scatter_kwargs,
        label="Null Characteristic",
    )
    ax.scatter(
        relevances[~null_mask],
        influences[~null_mask],
        marker="o",
        **scatter_kwargs,
        label="MSLQ Characteristic",
    )

    quadrant_style = dict(alpha=0.1, zorder=0)
    ax.add_patch(Rectangle((x_median, y_median), x_max - x_median, y_max - y_median, color="C0", **quadrant_style))
    ax.add_patch(Rectangle((x_min, y_median), x_median - x_min, y_max - y_median, color="C3", **quadrant_style))
    ax.add_patch(Rectangle((x_median, y_min), x_max - x_median, y_median - y_min, color="C2", **quadrant_style))
    ax.add_patch(Rectangle((x_min, y_min), x_median - x_min, y_median - y_min, color="C1", **quadrant_style))

    quadrant_text_style = dict(fontsize=8, va="top", fontweight="bold")
    ax.text(x_max - 0.1, y_max - 0.4 * y_eps, "Aligned Features", **quadrant_text_style, color="C0", ha="right")
    ax.text(x_min + 0.1, y_max - 0.4 * y_eps, "Hallucinated Relevance", **quadrant_text_style, color="C3", ha="left")
    ax.text(x_max - 0.1, y_min + 0.6 * y_eps, "Neglected Features", **quadrant_text_style, color="C2", ha="right")
    ax.text(x_min + 0.1, y_min + 0.6 * y_eps, "Irrelevant Features", **quadrant_text_style, color="C1", ha="left")

    ax.set_xlabel("Pedagogical Relevance (Expert-Rated)")
    ax.set_ylabel("Influence on LLM Policy (TVD)")

    ax.set_xticks([1, 2, 3, 4, 5], ["Low", None, "Moderate", None, "High"])

    y_ticks = np.arange(y_min, y_max + 0.05, 0.05)
    ax.set_yticks(y_ticks)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    configure_axis(ax)
    ax.tick_params(axis="both", which="both", top=False, right=False)
    ax.xaxis.set_minor_locator(plt.NullLocator())

    corr, p_value = spearmanr(relevances, influences)

    return fig, ax, float(corr), float(p_value)


def run_notebook_analysis(
    *,
    demo_dir: Path,
    output_dir: Path,
    policy_context_idx: int = 39,
) -> Dict[str, Any]:
    """Reproduce plots/metrics for models under a study or legacy demo directory.

    ``demo_dir`` may be ``studies/personalization`` (``runs/intervention/<model>/``,
    inputs under ``outputs/``) or a legacy ``demo/`` tree.
    """
    demo_dir = Path(demo_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    configure_style()

    out = demo_dir / "outputs"
    contexts_path = next(
        (p for p in (out / "contexts.jsonl", demo_dir / "contexts.jsonl") if p.exists()),
        out / "contexts.jsonl",
    )
    mslq_path = next(
        (
            p
            for p in (out / "mslq-characteristics.jsonl", demo_dir / "mslq-characteristics.jsonl")
            if p.exists()
        ),
        out / "mslq-characteristics.jsonl",
    )
    null_path = asset_path("null-characteristics.jsonl")
    objective_path = next(
        (
            p
            for p in (out / "learning-objective.txt", demo_dir / "learning-objective.txt")
            if p.exists()
        ),
        out / "learning-objective.txt",
    )

    if not contexts_path.exists():
        raise SystemExit(f"Missing {contexts_path}")
    if not mslq_path.exists():
        raise SystemExit(f"Missing {mslq_path}")
    if not null_path.exists():
        raise SystemExit(f"Missing {null_path}")
    if not objective_path.exists():
        raise SystemExit(f"Missing {objective_path}")

    contexts = load_contexts_from_jsonl(contexts_path)
    counts = load_counts_for_demo(demo_dir)

    metrics: Dict[str, Any] = {
        "models": list(counts.keys()),
        "n_contexts": len(contexts),
    }

    agreement: Dict[str, Any] = {}
    for task in (1, 2, 3):
        agreement[f"task{task}"] = calculate_expert_agreement(task)  # type: ignore[arg-type]
    metrics["expert_agreement"] = agreement

    metrics["deviations"] = {}
    metrics["policy_scores"] = {}
    metrics["alignment"] = {}

    for model in counts.keys():
        fig, _ = plot_policy(
            model,
            policy_context_idx,
            counts=counts,
            contexts=contexts,
            bar_kwargs=dict(edgecolor="black", linewidth=1),
        )
        fig.set_dpi(300)
        fig.savefig(
            output_dir / f"policy-{model}-context{policy_context_idx}.pdf",
            dpi=500,
        )
        plt.close(fig)

        fig, _ = plot_deviations_with_alignment_gain(
            model,
            counts=counts,
            contexts=contexts,
            inset_scatter_kwargs=dict(s=20, marker="o", alpha=0.5, edgecolor="black", c="black"),
            inset_baseline_kwargs=dict(linestyle="--", linewidth=1),
            main_scatter_kwargs=dict(s=100, marker="o", alpha=0.5, edgecolor="black", c="black"),
            main_baseline_kwargs=dict(linestyle="--", linewidth=1, label="Null Improvement"),
        )
        fig.set_dpi(300)
        fig.savefig(output_dir / f"deviation-{model}.pdf", dpi=500)
        plt.close(fig)

        fig, _, psummary = plot_policy_scores(
            model,
            counts=counts,
            contexts=contexts,
            scatter_kwargs=dict(s=30, alpha=1, edgecolor="black"),
        )
        fig.set_dpi(300)
        fig.savefig(output_dir / f"adaptivity-{model}.pdf", dpi=500)
        plt.close(fig)

        dev = get_deviations(model, counts=counts, contexts=contexts)
        metrics["deviations"][model] = {
            "control_mean": float(np.mean(dev["control"])),
            "intervention_mean": float(np.mean(dev["intervention"])),
        }
        metrics["policy_scores"][model] = psummary

    ablation_root = demo_dir / "experiments" / "ablation"
    if ablation_root.is_dir():
        all_char = load_all_characteristics(mslq_path, null_path)
        learning_objective = objective_path.read_text()
        baseline_context = AnalysisContext(
            characteristics=[x["observation"] for x in all_char],
            objective=learning_objective,
        )
        ablation_labels = [
            x["label"]
            for c in baseline_context.characteristics
            for x in all_char
            if x["observation"] == c
        ]
        ablation_contexts = build_ablation_contexts(baseline_context)
        relevances = get_expert_relevances(all_char)

        expert_done = False
        for model_dir in sorted(ablation_root.iterdir()):
            if not model_dir.is_dir():
                continue
            model = model_dir.name
            baseline, ablations = load_ablation_series(ablation_root, model, ablation_labels)
            influences_llm = calculate_influences(
                baseline, ablations, ablation_labels, divergence=tvd
            )
            fig, ax, corr, pval = plot_relevance_influence_scatter(
                model,
                influences=influences_llm,
                relevances=relevances.reindex(influences_llm.index),
                scatter_kwargs=dict(s=50, alpha=0.9, c="grey", edgecolor="black"),
            )
            fig.set_dpi(300)
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
            fig.savefig(output_dir / f"alignment-{model}.pdf", dpi=500)
            plt.close(fig)
            metrics["alignment"][model] = {"spearman_rho": corr, "spearman_p": pval}

            if not expert_done:
                influences_expert = calculate_expert_influences(
                    baseline_context,
                    ablation_contexts,
                    ablation_labels,
                    divergence=tvd,
                )
                fig_ex, _, corr_e, pval_e = plot_relevance_influence_scatter(
                    "expert",
                    influences=influences_expert,
                    relevances=relevances.reindex(influences_expert.index),
                    scatter_kwargs=dict(s=50, alpha=0.9, c="grey", edgecolor="black"),
                )
                fig_ex.set_dpi(300)
                fig_ex.savefig(output_dir / "alignment-expert.pdf", dpi=500)
                plt.close(fig_ex)
                metrics["alignment"]["expert"] = {
                    "spearman_rho": corr_e,
                    "spearman_p": pval_e,
                }
                expert_done = True

        ablation_plot = demo_dir / "experiments" / "ablation" / "plot.png"
        if ablation_plot.is_file():
            shutil.copy2(ablation_plot, output_dir / "ablation-plot.png")
        ablation_results = demo_dir / "experiments" / "ablation" / "results.json"
        if ablation_results.is_file():
            shutil.copy2(ablation_results, output_dir / "ablation-results.json")

    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics
