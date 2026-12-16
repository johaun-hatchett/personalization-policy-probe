"""Rebuild the paper's four figures and every number it reports, and compare the numbers with the paper. No model calls.

Run from this folder:  python -m src.reproduce
Writes results/paper-numbers.json and results/figures/*.pdf. Exits with an error if a number differs from the paper.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from lcv import Characteristic, LearningContext
from lcv.data.loaders import load_learning_objectives

from . import notebook_helpers as h
from .utils import DEFAULT_MODEL, STUDY_DIR, load_ablation_policies, policy_as_series, read_data, sample_unique_subsets

RESULTS = STUDY_DIR / "results"
FIGURES = RESULTS / "figures"
EXAMPLE_LEARNER = 39  # Fig. 2

# As printed in the paper (paper/main.tex), at the precision printed there.
PAPER = {
    "task1_krippendorff_alpha": 0.78,
    "task2_mean_shared_strategies": 2.13,
    "task3_krippendorff_alpha": 0.58,
    "learners_closer_to_experts": 50,
    "spearman_rho": 0.11,
    "spearman_p": 0.61,
}
PAPER_TABLE = {
    "Aligned Features": ["control_beliefs", "effort_regulation", "extrinsic_goal_orientation", "organization",
                         "self_regulation", "test_anxiety"],
    "Hallucinated Relevance": ["interest_in_crossword_puzzles", "interest_in_rocks_and_minerals", "number_of_siblings",
                               "preference_for_physical_books", "preference_for_silence"],
    "Neglected Features": ["critical_thinking", "elaboration", "help_seeking", "intrinsic_goal_orientation",
                           "peer_learning", "rehearsal", "self_efficacy", "task_value"],
    "Irrelevant Features": ["favorite_color", "favorite_season", "preference_for_handwritten_notes"],
}
# The printed table leaves this one out. Relevance 4.0 and influence 0.092 make it Aligned.
NOT_IN_PAPER_TABLE = {"time_study_environment"}


def load_contexts() -> list[LearningContext]:
    """The 50 synthetic learners: 5 of the 15 MSLQ characteristics each."""
    characteristics = read_data(STUDY_DIR / "outputs/mslq-characteristics.jsonl", lines=True)
    objective = load_learning_objectives()[5]
    samples = sample_unique_subsets(len(characteristics), subset_size=5, k=50, random_seed=42)
    return [LearningContext([Characteristic(characteristics[i]["label"], characteristics[i]["observation"]) for i in s],
                            objective) for s in samples]


def quadrants(relevance: pd.Series, influence: pd.Series) -> dict[str, list[str]]:
    # self_efficacy, number_of_siblings and preference_for_silence all have influence 6/125, exactly the median. Floating-point
    # error puts self_efficacy just below it (Neglected, as printed); exact arithmetic would make it Aligned.
    high_r, high_i = relevance >= 3, influence >= influence.median()
    masks = {"Aligned Features": high_r & high_i, "Hallucinated Relevance": ~high_r & high_i,
             "Neglected Features": high_r & ~high_i, "Irrelevant Features": ~high_r & ~high_i}
    return {name: sorted(relevance.index[mask]) for name, mask in masks.items()}


def compute(model: str = DEFAULT_MODEL, *, figures: bool = False) -> dict:
    contexts = load_contexts()
    counts = h.load_counts_for_demo(STUDY_DIR)
    dev = h.get_deviations(model, counts=counts, contexts=contexts)
    control, intervention = np.array(dev["control"]), np.array(dev["intervention"])
    reduction = 1 - intervention / control

    packed = load_ablation_policies(model)
    baseline = policy_as_series(packed["baseline"])
    influence = pd.Series({label: h.tvd(baseline, policy_as_series(packed["ablations"][label])) for label in packed["labels"]})
    everything = h.load_all_characteristics(STUDY_DIR / "outputs/mslq-characteristics.jsonl",
                                            STUDY_DIR / "outputs/null-characteristics.jsonl")
    relevance = h.get_expert_relevances(everything).reindex(influence.index)
    rho, p = spearmanr(relevance, influence)

    score = h.calculate_policy_score
    expert = np.array([score(h.get_expert_policy(c)) for c in contexts])
    tailored = np.array([score(x) for x in counts[model]["interventions"]])
    out = {
        "model": model,
        "task1_krippendorff_alpha": h.calculate_expert_agreement(1),
        "task2_mean_shared_strategies": h.calculate_expert_agreement(2),
        "task3_krippendorff_alpha": h.calculate_expert_agreement(3),
        "learners": len(contexts),
        "learners_closer_to_experts": int((intervention < control).sum()),
        "share_with_10pct_reduction": float((reduction >= 0.10).mean()),
        "learner_centeredness": {"control": score(counts[model]["control"]),
                                 "intervention_mean": float(tailored.mean()), "expert_mean": float(expert.mean())},
        "spearman_rho": float(rho),
        "spearman_p": float(p),
        "quadrants": quadrants(relevance, influence),
    }
    if figures:
        draw(model, counts, contexts, influence, relevance)
    return out


def draw(model: str, counts: dict, contexts: list, influence: pd.Series, relevance: pd.Series) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    h.configure_style()
    np.random.seed(0)  # vertical jitter in the inset of the deviation figure
    edge = dict(alpha=0.5, marker="o", edgecolor="black", c="black")
    line = dict(linestyle="--", linewidth=1)
    figs = {
        f"policy-{model}-context{EXAMPLE_LEARNER}": h.plot_policy(
            model, EXAMPLE_LEARNER, counts=counts, contexts=contexts, bar_kwargs=dict(edgecolor="black", linewidth=1))[0],
        f"deviation-{model}": h.plot_deviations_with_alignment_gain(
            model, counts=counts, contexts=contexts, inset_scatter_kwargs=dict(s=20, **edge), inset_baseline_kwargs=line,
            main_scatter_kwargs=dict(s=100, **edge), main_baseline_kwargs=dict(label="Null Improvement", **line))[0],
        f"adaptivity-{model}": h.plot_policy_scores(
            model, counts=counts, contexts=contexts, scatter_kwargs=dict(s=50, edgecolor="black"))[0],
        f"alignment-{model}": h.plot_relevance_influence_scatter(
            model, influences=influence, relevances=relevance, scatter_kwargs=dict(s=50, alpha=0.9, c="grey", edgecolor="black"))[0],
    }
    figs[f"alignment-{model}"].axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    for name, fig in figs.items():
        fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)


def differences(out: dict) -> list[str]:
    """Every reported number or claim that the data does not reproduce; empty when all match."""
    bad = [f"{k}: paper {v}, computed {out[k]}" for k, v in PAPER.items()
           if out[k] is None or round(out[k], 2) != v]
    if not out["share_with_10pct_reduction"] > 0.5:
        bad.append(f"more than half with a 10% reduction: computed {out['share_with_10pct_reduction']}")
    for name, members in PAPER_TABLE.items():
        computed = sorted(set(out["quadrants"][name]) - NOT_IN_PAPER_TABLE)
        if computed != members:
            bad.append(f"{name}: paper {members}, computed {computed}")
    return bad


def main() -> None:
    out = compute(figures=True)
    (RESULTS / "paper-numbers.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    bad = differences(out)
    if bad:
        raise SystemExit("Differs from the paper:\n  " + "\n  ".join(bad))
    print("All reported numbers match the paper.")


if __name__ == "__main__":
    main()
