# Personalization

**Paper:** Learning Context Matters: Measuring and Diagnosing Personalization Gaps in LLM-Based
Instructional Design. Published at AIED 2026
([Springer](https://link.springer.com/chapter/10.1007/978-3-032-29755-6_19)).

## Question

When an LLM plans instruction for one learner, does knowing who the learner is change its choices,
and does it change them the way an expert would?

## Design

- Synthetic learners with psychometrically grounded profiles (MSLQ), each turned into a learning
  context the LLM reads.
- The LLM picks instructional strategies from a fixed catalog, many times, with and without the
  learner's context. The repeated picks form a policy: how often each strategy is chosen.
- Subject matter experts give their own policies for the same learners, as a reference.
- A relevance-impact analysis removes one learner characteristic at a time to see which ones the
  LLM attends to, ignores, or reacts to when it shouldn't.

## What we found

- Giving the LLM the learning context changes its strategy choices in systematic, measurable ways,
  and moves its policy closer to the experts'.
- A lot of misalignment with the experts remains.
- Some characteristics that matter pedagogically are ignored, and some that shouldn't matter
  still shift the choices. Learning context shapes the plan, but doesn't reliably make it
  appropriate.

## Where things are

| Path | Contents |
| --- | --- |
| `src/reproduce.py` | Rebuilds the four paper figures and every reported number, and compares the numbers with the paper |
| `src/utils.py`, `src/notebook_helpers.py`, `src/plot_style.py` | Loaders, analysis and plots, figure style |
| `notebooks/01-mslq-context-generation.ipynb` | Synthetic MSLQ learners and contexts (`outputs/`); baseline and targeted policies (`runs/intervention/`) |
| `notebooks/02-expert-agreement-and-alignment.ipynb` | Expert reference policies, agreement, deviation from experts (Figs. 1-3) |
| `notebooks/03-relevance-influence-diagnosis.ipynb` | Characteristic ablations (`runs/ablation/`); relevance against influence (Fig. 4, characteristics table) |
| `outputs/`, `runs/` | Learner profiles; strategy counts for each model and condition. `runs/baseline.npz` and `runs/targeted.npz` are an earlier 60-trial run that nothing uses |
| `figures/` | Figures from the original analysis. The paper's deviation, adaptivity and alignment figures are these files |
| `results/` | What the code writes; only `paper-numbers.json` is tracked |
| `paper/` | Manuscript: an Overleaf clone with its own git repo, not part of this one. Tag `aied2026-camera-ready` |

The expert annotations and the strategy catalog ship with `lcv`.

## Reproduce

```bash
conda env create -f environment.yml
conda activate personalization
python -m src.reproduce
python -m pytest --timeout=60 -q
```

No model calls. Notebooks 02 and 03 also run from the saved counts. Notebook 01 calls the model only if
its saved outputs are missing (needs API keys in `.env`). The paper uses the `gpt-5.2-instant` runs.

Checked on 2026-12-16: every number in the paper's text matches. Figures show the same data as the
published ones, in the current plot style and colors; the inset of the deviation figure has random vertical jitter.

Two notes on the printed characteristics table:

- It leaves out Time and Study Environment, which is Aligned (relevance 4.0, influence 0.092).
- Self-Efficacy is printed as Neglected, but its influence (6/125) equals the median exactly. The rule counts
  a tie as high influence, so it should be Aligned; floating-point error put it just below.

## LCV version

Needs `lcv` `v0.2.0`, its first tagged release, or a later version that keeps the same functions.
`study-style` is optional and only changes how figures look.

This study finished before `lcv` had its current layout, so the code here was ported to it afterwards.

## License

MIT; see `LICENSE`.
