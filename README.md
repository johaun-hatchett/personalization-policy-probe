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

Manuscript in `paper/` (Overleaf clone). Analysis notebooks in `notebooks/`, helpers in `src/`;
`src/README.md` covers which notebook makes which figure and how to rerun them.
