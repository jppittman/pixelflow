# CLAUDE.md

@AGENTS.md

Every shared rule lives in `AGENTS.md`, imported above. Only what is specific to
Claude Code belongs here.

- The role personas (algebraist, numerics, language mechanic, refactor,
  reviewer) are in `.claude/agents/`. The skills are in `.claude/skills/`
  (`denotational-design`, `ontology`) and `.agents/skills/` (`pixelflow-kernel-author`,
  which every kernel for a scene, a UI surface or an audio cue starts from,
  and `vesper-outfits`).
- When choosing build commands in Claude Code, follow the Bazel-first
  instructions under [Build Commands](AGENTS.md#build-commands). Use the
  [shared cache](BAZEL.md) across Claude worktrees.
