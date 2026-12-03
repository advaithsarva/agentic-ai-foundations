# Session log
<!-- last_commit: 4cd9df5dc625a8de93b5172090ba994fa7439480 -->

Append-only. One entry per work session, newest at the bottom. This exists
because work on this project happens across different machines, IDEs, and
tool sessions that don't share memory with each other -- this file is the
one thing that does.

**Mode: solo.** Just your own running notes -- first person, informal is fine.

---
## 2026-11-16

<!-- TODO: what happened, what was decided, what's unresolved/next. -->

Commits since last entry:
```
4cd9df5 2026-10-01 Force UTF-8 stdout so live model output prints on a Windows console
bf6f764 2026-09-26 Show memory persisting across sessions, not just within one run
498a685 2026-09-26 Add a Groq (gpt-oss) calling path alongside Anthropic/OpenAI
ab77e73 2026-09-24 Close two rubric gaps: a real tool-execution-error demo, a real vector DB
2266c9a 2026-09-24 Agentic AI Assignments 1 and 2: ReAct loop and memory/reflexion, from scratch
```

---

## 2026-12-02

Engineering loop run by Claude (standard depth: baseline tests, UI and backend start check, ruff bug-class lint, passive secrets scan).

- Tests: **SMOKE ONLY** (syntax-only smoke test; corrected the same day from PASS, it is not a behaviour test) `pytest` - 1 passed, 1 warning in 0.55s
- UI/backend: PASS: starts through the launcher and renders (ZERO spec)
- Changed: 
  - added `test_smoke_syntax.py`: a syntax-only smoke test (proves files parse, nothing more; replace with real tests)
- Nothing committed. Report: `C:\Projects\engineering\projects\agentic-ai-foundations.md`

---
