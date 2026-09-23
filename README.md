# agentic-ai-foundations

Two single-file agent implementations, no framework, no SDK — the model call
in both is a raw HTTPS POST to the Anthropic or OpenAI REST API via Python's
stdlib `urllib`. Nothing here imports `langchain`, `openai`, `anthropic`, or
any agent framework.

Both scripts run with **no API key**: with neither `ANTHROPIC_API_KEY` nor
`OPENAI_API_KEY` set, they fall back to a small scripted offline demo instead
of exiting, so the loop mechanics (parsing, tool validation, retry-on-error,
memory retrieval, reflexion) can be checked without a paid credential. A real
key switches to a live model automatically — first one found wins, Anthropic
before OpenAI.

## `assignment1_react_agent.py` — ReAct loop

A `Thought -> Action -> Action Input -> Observation` loop over two tools
(`calculator`, `search`), each described by a hand-rolled JSON Schema and
validated against it before it runs. A malformed `Action Input` (wrong key
name, bad JSON, wrong type) becomes an `Observation` fed back to the model —
one retry, then a stated failure — rather than a crash.

```bash
python assignment1_react_agent.py "what is 12 * (7 + 3)?"
python assignment1_react_agent.py "who is the CEO of Acme Corp?"
python assignment1_react_agent.py "what is 100 / 0?"          # genuine tool execution error
python assignment1_react_agent.py --demo "anything"   # force the offline scripted demo
```

The `calculator` tool evaluates arithmetic via a whitelisted-AST walk
(`ast.parse` + a fixed operator table), not `eval` — a model-generated
expression can't reach outside arithmetic no matter what string it produces.
The three offline-demo branches cover the three cases the assignment asks
for separately: a **malformed argument** (wrong key name — `12 * (7 + 3)`),
a **tool execution error** on well-formed input (`100 / 0` — the tool runs
and fails internally), and a clean **search** call with no error at all.

## `assignment2_memory_reflexion_agent.py` — memory + reflexion

Two agents in one file:

- **Memory**, behind one interface (`add`/`search`), two backends, picked
  automatically by `get_memory()`:
  - **`ChromaMemory`** — a real `chromadb` `PersistentClient` collection
    (HNSW index, on-disk persistence) when `chromadb` is installed.
  - **`Memory`** — a JSON file plus a linear cosine-similarity scan, used
    when it isn't. At a few hundred turns that scan is single-digit
    milliseconds, so the *demo* doesn't need a vector database even though
    a real one is one `pip install` away.

  Both use the same deterministic hashed bag-of-words vector as the
  embedding (`_embed`), so neither needs a model download and the two
  backends return the same scores on the same input — verified by running
  `memory-demo` with and without `chromadb` installed.
- **`reflexion_fix`** — runs a function against test cases; on failure, turns
  the failing cases into a critique, asks the model for a patch, and repeats
  until the tests pass or a step budget runs out.

```bash
python assignment2_memory_reflexion_agent.py memory-demo
python assignment2_memory_reflexion_agent.py reflexion-demo
python assignment2_memory_reflexion_agent.py --demo reflexion-demo   # force the offline scripted patch
```

`reflexion-demo` ships one deliberately buggy function
(`running_average`, off-by-one in the denominator) and fixes it in two
attempts — the failing-test output and the critique that drove the fix are
both printed, not just the final passing state.

## Why raw HTTP instead of the official SDKs

Two fields (`model`, `messages`) and one header (`x-api-key` /
`Authorization`) is the entire integration surface either provider needs for
this assignment. Adding `anthropic`/`openai` as a dependency for that would
be exactly the kind of unnecessary addition the sibling repos in this
account avoid — see `local-pdf-rag`'s "check the dependency you already have
before adding one."

## Requirements

Python 3.9+. `assignment1_react_agent.py` is standard library only, always.
`assignment2_memory_reflexion_agent.py` runs on the standard library alone
too, falling back to the JSON-file memory store — `pip install chromadb` is
optional, for the real vector-database backend. Neither script needs an API
key to run in offline demo mode; a real run needs `ANTHROPIC_API_KEY` or
`OPENAI_API_KEY` set in the environment.
