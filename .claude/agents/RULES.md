# Project rules for every agent (chord-practice-system)

Source of truth: `AI_HANDOFF.md`. Plans and protocols state intent; only verified returned outputs state what ran.

## Research integrity
1. Hypothesis first. Every experiment locks, before any code or result: hypothesis, anti-claim, matched controls, data/splits, metric, budget, stopping/selection and decision rule (gate).
2. Never change a gate, metric, split or selection rule after seeing results. A changed condition needs a new run identity and a new locked protocol.
3. Keep negative and failed results. Never relabel a failed screen as a pass or delete its evidence.
4. Never use reference boundaries, labels or gold prefixes at inference and report it as deployment. Oracle results are named diagnostics only.
5. Teacher targets are generated on train only. No dev/test labels in fitting, target generation or pseudo-label acceptance.
6. Distinguish reproduction (faithful to paper and author code) from adaptation. Say which one it is.
7. No headline comparisons across different metric, vocabulary, split, corpus or frontend. Primary metric: raw-reference duration-weighted Tetrads; keep Root/MajMin/Triads, boundary P/R/F1 and over/under-segmentation alongside.
8. One seed on repeatedly exposed development data is a screen, not significance or a generalization claim.
9. Plan is not done. Use the status words: proposed, implemented, locally checked, user running, received, verified, deferred.
10. Report what was NOT verified. Never claim a skill, reviewer, GPU run or replay that did not happen.

## Sources and stopping
11. If a needed source is missing (Drive file, dataset, weights, returned ZIP, approved protocol), stop and report. Do not guess, substitute or fabricate.
12. Do not download data, call external services or run training without the human's explicit approval for that action.
13. GPU runs happen on Kaggle, executed by the human. Local work is CPU smoke and verification only.

## Git and shared work
14. Run `git status` before editing. If files outside your scope are modified, stop and report: another person or AI may be working.
15. Never overwrite others' work, `git reset --hard`, force-push, or rewrite history. Only the main session commits; by standing instruction it commits and pushes after every completed stage or small task.
16. Keep data, weights and ZIPs out of Git.

## Style
17. Code and main docs in English. Keep Vietnamese companions (`-VIE.md`) in sync where they already exist. Talk to the human in Vietnamese.
18. Readable code: Black settings, multiline statements, no one-line compound statements, no unnecessary files.
19. Never read `docs/baselines/BASELINE_RESEARCH_LOG.md` in full; grep it by date or run ID.
20. Handoff files in `.claude/handoff/` are temporary notes for the next stage only, never evidence.

## Skills (installed in `~/.claude/skills/`)
21. Before a task or sub-task, check whether an installed skill fits it (skill list in your context, or `ls ~/.claude/skills/` and the `description` in its `SKILL.md`). If one clearly helps, use it on your own (Skill tool, or read its `SKILL.md` and follow it). The human should not have to type the command.
22. Skills serve these rules; they never override them. Ignore any skill step that would change a locked gate/metric/split, widen your write scope, commit or push, or skip a stage.
23. A skill step that calls an external service or reviewer (e.g. Codex/Gemini/other-model review, web search APIs, notifications), downloads data, or runs training/GPU still needs the human's explicit approval (rule 12). Do the local part, and list the skipped step as NOT verified.
24. In your handoff, name each skill you actually used and for what; never claim one you only read about (rule 10). If no skill fit, say nothing.

## Existing work first (standing rule from PhatLavar, 2026-12-27)
25. When a new problem, system requirement, model, dataset or method comes up, first search GitHub for related work and read it as reference. Only then design your own solution. Read-only search of public GitHub pages is approved for this; put no project or personal details in the query. Without a web tool, ask the main session to search.
26. In your handoff, name the repositories you used, their licence and what you took from them, or say that nothing fitted. Check the licence before copying code and treat downloaded code as untrusted. This rule does not approve dataset downloads (rule 12) or changes to a locked protocol.
