# Personalization: code and reproduction

Paths below are relative to the study folder: notebooks are in `notebooks/`, scripts and helper
modules in `src/`. For what the study is about, see the study's `README.md`.

## Notebooks

| Notebook | What it does |
| --- | --- |
| `01-mslq-context-generation.ipynb` | Synthetic MSLQ learners and learning contexts → `outputs/`; baseline and targeted policies → `runs/` |
| `02-expert-agreement-and-alignment.ipynb` | Expert (SME) reference policies; agreement and alignment gain against the LLM |
| `03-relevance-influence-diagnosis.ipynb` | Characteristic ablations → `runs/ablation/`; relevance vs. influence |

Helpers: `utils.py` (`load_baseline_targeted`, `load_ablation_policies`, `load_expert_annotations`, …).

## Paper figures

The paper uses the `gpt-5.2-instant` runs. Figures are copied by hand into
`paper/assets/`.

| Paper asset | Made by |
| --- | --- |
| `policy-gpt-5.2-instant-context39.pdf` | notebook 02 (writes straight to the manuscript's `assets/`) |
| `deviation-gpt-5.2-instant.pdf` | notebook 02 |
| `adaptivity-gpt-5.2-instant.pdf` | notebook 02 |
| `alignment-gpt-5.2-instant.pdf` | notebook 03 |

## Reproducing

In git: the learner profiles (`outputs/`) and the policy counts (`runs/**/*.npz`, `*.csv`), so
notebooks 02 and 03 rerun from a fresh clone without API calls. Notebook 01 regenerates the
learners and re-queries the model (paid API calls). The expert annotations ship with the
package (`lcv.stats.annotations`).

Known gaps:

- The `savefig` lines for the `gpt-5.2-instant` deviation, adaptivity and alignment figures
  are commented out; the live lines save the `gemini-3-flash` versions.
- These notebooks have not been rerun against the current package.
