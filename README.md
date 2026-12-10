# ARC Prize 2026 – ARC-AGI-2 (Kaggle): silver-medal solution and retrospective

Final: **private 40.83 (rank 93 / 3,543, silver medal)**, public 50.56 (rank 69).
Selected submissions: exp157 v2 (public 50.56 → private 40.83, the counted one) and exp127 (public 44.86 → private 37.92).

The task: solve hidden ARC-AGI-2 grid-reasoning tasks (240 tasks, public 120 + private 120 scored in the same run) inside a Kaggle notebook on 4× L4 with a 12-hour limit and no internet.

## The solution (exp157 v2)

| part | what it is |
|---|---|
| model | Qwen3.8-27B (official FP8), served with vLLM 0.32 on 4× L4 |
| how it answers | **direct answer**: long thinking (up to 61k tokens), then the output grid is written directly (no program synthesis) |
| prompt additions | grid-size line ("lbl") + a **facts block** computed on CPU (background colour, cells per colour, same-colour objects, cells that change in each train pair, per-row runs) |
| speed | MTP-2 speculative decoding, `use_local_argmax_reduction`, `NCCL_BUFFSIZE` |
| recovery | **rescue** (if an attempt runs out of tokens, continue the same thinking and force an answer instead of re-running), **fill** (use idle slots for remaining jobs) |
| training | LoRA (r16) trained on 275 correct solutions from DeepSeek-V4.1-Flash (distillation, "sft126"), then **baked into the FP8 weights** (removes the ~4.7% per-step LoRA kernel cost) |
| time | stop generation and write answers at 11.80 h after container start |

## What we learned (the useful part)

1. **The base decided the score, not the tweaks on top.** Most top teams ran Qwen3.8-Flash-Next as a multi-turn Python-REPL agent that checks its transform on the train pairs. We had closed Flash-Next after measuring it only as a direct answerer ("indistinguishable from 27B"). The winners' setups were not known until the post-deadline writeups, and the public signals in October were mixed, but the strongest *publicly known* way to use Flash-Next at the time (the agent harnesses of the ARC-AGI-3 Milestone 2 winners, released 10-01) was available and we did not test it. After the deadline, the 10th-place public notebook submitted unchanged scored **private 89.17** (late, unranked) vs our 40.83. Lessons: before closing a candidate base, test it at least once in the strongest configuration publicly known at that moment, and write which configuration was tested; when the gold line jumps beyond anything public explains, search for the top teams' base before stacking more tweaks.
2. **Run-to-run noise was twice our estimate.** Same-config resubmissions gave SD ≈ 2.95 (public) / 3.23 (private), so a single-vs-single comparison needs ~8 pt (~10 tasks) to read. Only one of our own changes (the facts block) cleared that line on both public and private.
3. **Within one line of work, public did not predict private** (Pearson −0.19 over 26 runs of one line, −0.03 over 8 runs of another; 0.93 across lines). Our public-best run was our 2nd-best private; our best in-deadline private run (46.25) was not selected. No choice of 2 in-deadline runs would have changed the medal colour.
4. **Our local measures were never validated against the LB.** The adapter-selection score had Spearman 0.00 with private. Check early, with 2–3 dissimilar submissions, whether the local measure predicts the LB.
5. **Spend time on the base first; distillation and speed tuning after.** Our last week went to 27B distillation and speed; neither appears in the top teams' winning recipes.
6. **Use the time, or form a team.** The competition ran for about seven months, but we only started in earnest one month before the deadline (after concluding in July that the public-notebook line was a dead end), and we stayed solo. In a resource-hungry competition like this one, going solo means using the full period; with limited time and compute, form a team before the merger deadline. Overall, given the Flash-Next miss, a solo one-month effort got reasonably far, and it gave us hands-on experience with LoRA distillation, FP8 weight baking and vLLM serving optimisation.

## Layout

- `slides/` — retrospective slides in Japanese (Slidev source `slides.md`, `style.css`, exported `arc-agi-2-retro.pdf`)
- `reports/retro/` — the written retrospective in Japanese: `article.md` (the article), `facts.md` (fact table with sources) and `scripts/` (the calculations behind it)
- `experiments/expNNN/README.md` — the experiment notes in Japanese (158 notes, exp004–exp163: hypothesis, setup, runs, result, decision), as-is. Only the notes are included; the experiment code, notebooks and run logs are not (the final solution's code is in `solution/`).
- `wiki/` — the project wiki in Japanese, **as-is** (not tidied up for publication): handoffs and their history, strategy notes, analysis notes (AN), research notes on other teams' writeups and external papers, the submission ledger (`experiments/submissions.csv` with public and private scores) and the list of what did not work (`experiments/guardrails.md`). Links to experiment code, `scripts/` or `data/` of the private working repository are broken here; some links inside `wiki/history/` were already broken because those files were moved there from `wiki/`. Local paths were replaced with `~` / `<Google Drive>`.
- `solution/notebook/` — the final Kaggle notebook (`exp157_merged_l4.ipynb`) and its kernel metadata (datasets / models it attaches)
- `solution/merge_fp8/` — baking the LoRA into the official FP8 block-quantized weights (`merge_lora_fp8.py`, tests, manifest), and the notebook builder
- `solution/sft_distill/` — building the distillation SFT set from DeepSeek-V4.1-Flash solutions and the Colab LoRA training notebook

Scripts reference local paths and private Kaggle datasets/models of the author and are provided as-is for reference; competition data, run logs and weights are not included.

## Acknowledgements

Thanks to the ARC Prize Foundation and Kaggle for running the competition, and to everyone who shared public notebooks and writeups.
