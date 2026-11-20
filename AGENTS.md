# AGENTS.md

Instructions for coding agents other than Claude Code (Codex, Copilot agents, etc.) working in this repo.
This file only points to the real instructions; it does not repeat them.

## Read first, in this order
1. `CLAUDE.md` (repo root): goal, hard rules, robustness requirements, layout, full spec of every
   stage, config defaults, environment, open questions and the Status log. It is the source of truth.
   Read it fully, then the last 3 Status log entries, and continue from there.
2. `docs/PROJECT_CONTEXT.md`: background on the FYP (motivation, research question, team, papers).
3. `docs/PLAYBOOK.md`: the stage-by-stage prompts the owner uses.
4. `docs/DECISIONS.md`: every non-obvious decision so far, with reasons.

## Rules
- Every hard rule in `CLAUDE.md` section 3 applies to you exactly as written.
- Never touch `data/raw/`: no modifying, renaming, moving or deleting raw videos.
- Never upload or send faces, video, frames, crops, contact sheets or audio to any online service,
  API or chat. Everything runs locally. Never commit media (see `.gitignore`).
- Never guess labels; splits are always by speaker.
- All parameters go in `configs/pipeline.yaml`; reuse the shared Stage 0 modules in
  `src/preprocessing/` (config, runinfo, failures, runner, tools, cli).

## After every stage (or any finished piece of work)
- Run `python -m pytest -q` and keep it green.
- Append a short entry to the Status log at the bottom of `CLAUDE.md`: what was done, what is next,
  what is blocked.
- Add an entry to `docs/DECISIONS.md` for every non-obvious choice (format described there).
- Commit with a clear message.

If anything here seems to conflict with `CLAUDE.md`, `CLAUDE.md` wins; ask the owner when unsure.
