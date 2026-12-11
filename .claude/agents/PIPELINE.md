# Agent pipeline — chord-practice-system

Agents run strictly in sequence; never two at once. All agents read `.claude/agents/RULES.md` first.
`AI_HANDOFF.md` is the single source of truth. Handoff files are temporary notes for the next stage only.

## Stages

| # | Agent | Writes | Next |
|---|---|---|---|
| 01 | `protocol-designer` | `.claude/handoff/01-protocol-designer.md` | H1, then 02 |
| 02 | `implementer` | code/config/notebook/tests/tools, `reports/**/setup-*.json`, `.claude/handoff/02-implementer.md` | 04 |
| 03 | `result-verifier` | `reports/**/result-verification.json`, `.claude/handoff/03-result-verifier.md` | 04 |
| 04 | `doc-keeper` | `AI_HANDOFF.md`, `docs/**` (+VIE), research log, `.claude/handoff/04-doc-keeper.md` | main session |

## Modes

**Mode A — design and implement:** 01 → [H1] → 02 → 04 → [H2] → [H3 human runs Kaggle]
**Mode B — results returned:** 03 → [H4] → 04 → [H5]

Not every cycle needs every stage. A docs-only decision may run 04 alone, with the decision passed by the main session.
A zero-training analysis (e.g. a frozen-output diagnostic) still uses mode A, then mode B on its saved outputs.

## Human checkpoints

| ID | When | Human action |
|---|---|---|
| H1 | After 01 | Approve, edit or reject the protocol. On approval the main session appends `LOCKED by PhatLavar on <date>` to the 01 handoff. |
| H2 | After 04 in mode A | Main session commits and pushes (standing approval); human reviews the pushed commit. |
| H3 | After H2 | Upload Kaggle Input, run the notebook, put the returned ZIPs in `runs/imports/`, tell the main session. |
| H4 | After 03 | Read the gate verdict; decide the next direction (recorded by 04). |
| H5 | After 04 in mode B | Main session commits and pushes (standing approval); human reviews the pushed commit. |

Any download, external service call or training also needs explicit human approval at the moment it is needed.

## How the main session runs a stage

1. Check `git status`. If someone else's changes are present, ask the human before continuing.
2. Before mode A starts, delete the previous cycle's `.claude/handoff/0*.md` (they are not evidence).
3. Invoke the agent with the Agent tool (`subagent_type` = agent name). In the prompt, pass only: the experiment name, the paths it needs, and any human decision verbatim. Do not pass your own reasoning.
4. For `result-verifier`, pass only the protocol doc path, config path and ZIP paths. Never paste the implementer's handoff.
5. Read the agent's handoff file, summarize it to the human in Vietnamese, and stop at the checkpoint.
6. If an agent stopped early, report the blocker to the human; do not run the next stage.
7. Standing instruction from PhatLavar (2026-12-11): after every stage or small task that changes tracked files, commit and push to `origin main` without asking (subject proposed by `doc-keeper` when it ran). Fetch first; never force-push.

## Known limits

- Path restrictions are enforced by agent instructions, not by a sandbox.
- `result-verifier` is independent by context isolation only; it is the same model family. No cross-model reviewer is installed.
- Built-in `Explore` covers ad-hoc lookups; no separate explorer agent exists.
