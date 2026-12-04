# Design notes: why the defaults are what they are

This file explains the knobs in `Config` (agent/core.py) that decide when the agent stops,
and the guarantees the tests hold it to. The numbers are engineering choices for small local
models (qwen3 4B/8B class), not values derived from a paper. Each section gives the reasoning,
what the test suite checks, and when you should change the number.

## The loop in one paragraph

Research writes a plan and a **fixed rubric** (4-7 weighted criteria, weights normalized to
100). Generate builds a candidate, runs the free checks (syntax + verify commands), and has
the grader score it `grader_votes` times. Each criterion takes the **median** of its votes;
the candidate's score is the weighted sum minus 5 points per failing check (capped at 40).
A candidate is kept if it beats the best by `min_gain`, otherwise it is trashed and the plan's
steps (never the rubric) are revised. The loop stops at `target_score`, after `patience`
trashes in a row, at `max_candidates`, or when the budget runs low.

## `target_score = 85`

Scores are `sum(weight * criterion_score / 10)`, so 85 means "the weighted average criterion
is 8.5 out of 10". In grader terms that is "every criterion at least good (8), most of them
very good (9)". A single failing verify command or syntax error costs 5 points, so a candidate
with one broken check needs a raw 90 to pass, three need a perfect 100, and **four or more
failing checks make the target unreachable**, which is the property we actually want.

- Why not 90+: with 4B-8B graders a 10/10 is rare even for correct work, so 90 makes most
  runs end on `patience` or `max_candidates` rather than on quality. The safety-critical
  profiles (`civil-structural`, `mechanical`) do raise it to 90, and pay for it with 5 votes.
- Why not lower: quick mode uses 80 because its deliverables (lists, letters) have no
  verify commands, so the check penalty, which is what makes 85 strict, never applies.

Tests: `test_each_syntax_error_costs_five_points`, `test_penalty_is_capped_at_forty`,
`test_stops_as_soon_as_target_is_reached`, `test_safety_critical_profiles_raise_the_bar`.

## `grader_votes = 3`, `vote_agree = 5`

A single LLM-as-judge call is noisy and position-biased: the same answer scores differently
across calls, and rubric items listed first are favored (Zheng et al., 2023). Sampling several
judgments and taking the consensus is the same idea as self-consistency decoding (Wang et al.,
2022). Each vote here is made different on purpose: a different reviewer framing, the rubric
rotated by one position, and a higher temperature (0.2, 0.35, 0.5, ...).

Three is the smallest count with a real median: **one outlier vote, harsh or lenient, cannot
move the result**. Five tolerates two outliers, which is why the safety-critical profiles use
it. The median is taken per criterion, not per total, so a grader that is harsh on one
criterion only is outvoted on that criterion only.

The early skip: if votes 1 and 2 are within `vote_agree` points, vote 3 is not run. The
median of three values always lies between the other two, so on a single number a third
vote could only have landed the result inside the [v1, v2] interval (5 points wide); with
two votes the agent uses their mean, the middle of that interval. The skip therefore changes
a candidate's total by at most about 2.5 points, roughly the size of `min_gain`, and it saves a third of the grading calls whenever the grader is
consistent. (Per-criterion medians make this an approximation, not a strict bound.)

Tests: `test_median_is_taken_per_criterion_not_per_total`, `test_one_outlier_vote_cannot_move_the_median`,
`test_two_agreeing_votes_skip_the_third`, `test_agreement_threshold_is_inclusive`,
`test_votes_are_independent_framings_temperatures_and_rubric_order`.

## `patience = 2`, `min_gain = 2`, `max_candidates = 5`

`patience` is early stopping in the usual sense (Prechelt, 1998): stop when more work has
stopped producing improvement. One trash is weak evidence; each trash already triggers a
redesign, so the second candidate after a trash is the first test of a *new plan*. If that
fails too, two different plans have failed to beat the best, and a third attempt mostly
spends time. On a laptop-class GPU a full candidate (1 generation + 2-3 grades) takes
minutes, so the saving is real.

`min_gain = 2` stops grader noise from counting as progress: a candidate that scores 1
point higher is within what a re-grade of the same files can produce, so keeping it would
reset `patience` for nothing.

`max_candidates = 5` bounds the worst case. With patience 2, the most model calls a full run
can make is: 3 for research (queries, notes, design) + 5 candidates x (1 generation + 3
votes) + 2 redesigns + 2 for finalize (review, fix) = 27. No redesign runs after the last
candidate, since nothing would use it.

Tests: `test_candidate_must_beat_best_by_min_gain`, `test_patience_counts_consecutive_trashes_and_resets_on_keep`,
`test_redesign_runs_after_a_trash_but_not_before_stopping`, `test_no_redesign_after_the_last_candidate`,
`test_max_candidates_reached_when_always_improving_below_target`.

## Budget: `max_total_tokens = 250_000`, `finalize_reserve = 0.15`, `max_runtime_s = 1800`

Free models cost time, not money, but free hosted tiers rate-limit by tokens. Generation and
grading stop at 85% of the token budget so finalize (review + one fix pass) always has room;
a run that ends without its report is worse than one that ends with a lower score.

Tests: `test_budget_exhausted_on_tokens`, `test_low_budget_stops_voting_early`, `test_no_budget_means_no_candidates`.

## Rubric rules

- Weights are normalized to sum to 100. A criterion with a missing, zero or non-numeric
  weight gets the average share of the others. (Before this revision a missing weight was
  added on top, so a rubric could total 150 and a candidate could "pass" with a weak score.)
- Domain profiles force their criteria into the rubric but take at most 60 of the 100
  points, so at least 40 always belong to the task itself.
- A criterion the grader skips, misnames, or scores with a non-number (including `"NaN"`)
  scores 0, never 10. Names match case- and whitespace-insensitively.

Tests: `test_missing_weight_gets_average_share_and_total_stays_100`,
`test_merge_profile_rubric_caps_domain_share_at_60`, `test_unparseable_scores_count_as_zero_not_ten`,
`test_criterion_the_grader_skipped_scores_zero`.

## Seams

Three small protocols let you replace the parts that touch the outside world without
touching the pipeline:

| Seam | Protocol | Default | Replace it to |
|---|---|---|---|
| model | `core.LLM` | `OllamaLLM` | use any backend; `FakeLLM` for offline runs |
| web | `research.WebSearcher` | `DefaultWebSearcher` (ddgs, then Wikipedia + arXiv) | use a paid search API, an intranet, or canned results |
| tools | `tools.ToolInstaller` | `LocalToolInstaller` (`./.agent_tools`) | install inside a container, or not at all |

```python
from agent import Agent
agent = Agent(llm=my_llm, searcher=my_searcher, installer=my_installer)
```

The test suite drives the whole pipeline through these seams, with no network and no installs.

## Trust model

- Registry recipes (`tool_registry.json`, `$AGENT_TOOL_REGISTRY`) are trusted.
- Tool specs written by the model are not: they cannot run `post` steps, can only download
  from GitHub / PyPI / npm hosts, every install goes through `approve()`, their `import`
  probe must be a plain module name, and their `check` may only be `<a program the spec
  provides> [--flags]`.
- **Verify commands run model-written code.** They run in a temp copy of the candidate, with
  no shell and an allow-list of programs, but `python`, `make`, `node` and the rest can do
  anything your user account can. Run the agent in a container or VM if that matters to you.

## Recalibrating

The report already logs every vote and the spread per candidate. If your grader model's
spread is regularly above 20 points, raise `grader_votes`; if votes 1 and 2 nearly always
agree, drop to 2 and save the calls. If most runs stop on `patience` just below the target,
the target is too high for your grader, not the generator.

## References

- Wang, X. et al. (2022). *Self-Consistency Improves Chain of Thought Reasoning in Language
  Models.* arXiv:2203.11171.
- Zheng, L. et al. (2023). *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.*
  arXiv:2306.05685. (Position bias and judge inconsistency.)
- Prechelt, L. (1998). *Early Stopping — But When?* In Neural Networks: Tricks of the Trade,
  Springer LNCS 1524.
- Robertson, S. & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and
  Beyond.* Foundations and Trends in IR. (The `k1 = 1.5`, `b = 0.75` used in local RAG.)
