# CLAUDE.md

@AGENTS.md

Every shared rule lives in `AGENTS.md`, imported above. Only what is specific to
Claude Code belongs here.

- The role personas (algebraist, numerics, language mechanic, refactor,
  reviewer) are in `.claude/agents/`, and the skills in `.claude/skills/`.
- When choosing build commands in Claude Code, follow the Bazel-first
  instructions under [Build Commands](AGENTS.md#build-commands). Use the
  [shared cache](BAZEL.md) across Claude worktrees.
