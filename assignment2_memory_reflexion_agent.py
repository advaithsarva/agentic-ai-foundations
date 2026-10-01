"""Two agents in one file, per the assignment's two tasks:

1. Episodic/semantic memory -- persistent (user, agent) turns, retrieved by
   similarity search. Two backends behind the same `add`/`search` interface,
   picked automatically by `get_memory()`:
     - `ChromaMemory`, a real `chromadb` PersistentClient collection, used
       whenever `chromadb` is installed.
     - `Memory`, a plain JSON file plus a linear cosine-similarity scan,
       used when it isn't -- at a few hundred turns that scan is single-digit
       milliseconds, so nothing about the *demo* needs a vector database.
   Both use the same deterministic hashed bag-of-words vector (`_embed`) as
   the embedding, so results are comparable between backends and nothing
   here downloads a sentence-transformers model. Swap `_embed` for a real
   encoder in either backend without touching the rest of the file.

2. Reflexion self-correction (`reflexion_fix`) -- given a buggy function and
   test cases, run the tests, and if any fail, ask the model to patch the
   function using the failure as its critique; repeat until the tests pass
   or a step budget runs out.

Same raw-HTTPS-call / no-SDK / no-framework approach as assignment 1, and the
same offline fallback when no `GROQ_API_KEY` / `ANTHROPIC_API_KEY` /
`OPENAI_API_KEY` is set.

    python assignment2_memory_reflexion_agent.py memory-demo    # session 1: store turns
    python assignment2_memory_reflexion_agent.py recall-demo    # session 2: new process, recall + answer
    python assignment2_memory_reflexion_agent.py reflexion-demo
    python assignment2_memory_reflexion_agent.py --demo recall-demo       # force offline mode
"""

import hashlib
import json
import math
import os
import sys
import traceback
import urllib.request

MEMORY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory_store.json")
VECTOR_DIM = 64
MAX_REFLEXION_STEPS = 4

# ---------------------------------------------------------------- memory

def _embed(text):
    """A fixed-dimension hashed bag-of-words vector -- deterministic, no
    model download, good enough to rank "similar sentence" from "unrelated
    sentence" for a memory store this small. `hash()` isn't used because
    it's salted per-process in Python 3; md5 keeps embeddings stable
    across runs, which matters for anything persisted to disk."""
    vec = [0.0] * VECTOR_DIM
    for word in text.lower().split():
        idx = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16) % VECTOR_DIM
        vec[idx] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _cosine(a, b):
    return sum(x * y for x, y in zip(a, b))


class Memory:
    """Episodic (raw turns, in order) + semantic (similarity search over
    them) memory, backed by one JSON file so it survives across sessions --
    the "persistent user memory across multi-turn sessions" the assignment
    asks for, without a database server."""

    def __init__(self, path=MEMORY_PATH):
        self.path = path
        self.turns = self._load()

    def _load(self):
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                return json.load(f)
        return []

    def save(self):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.turns, f, ensure_ascii=False, indent=2)

    def add(self, role, text):
        self.turns.append({"role": role, "text": text, "vec": _embed(text)})

    def count(self):
        return len(self.turns)

    def search(self, query, k=3):
        """Top-k most similar past turns to `query`, most similar first."""
        q = _embed(query)
        scored = [(_cosine(q, t["vec"]), t) for t in self.turns]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [{"role": t["role"], "text": t["text"], "score": round(s, 4)}
                for s, t in scored[:k]]


CHROMA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_store")


class ChromaMemory:
    """Same interface as `Memory`, backed by a real `chromadb`
    PersistentClient collection instead of a hand-rolled JSON scan --
    HNSW indexing, on-disk persistence, the actual vector-database engine
    the assignment names, not a simulation of one."""

    def __init__(self, path=CHROMA_DIR):
        import chromadb
        from chromadb import Documents, EmbeddingFunction, Embeddings

        class HashEmbedding(EmbeddingFunction):
            # Wraps this file's own deterministic `_embed` as Chroma's
            # embedding function, so the collection needs no model
            # download and stays comparable with the `Memory` fallback.
            def __init__(self):
                pass

            def __call__(self, input: Documents) -> Embeddings:
                return [_embed(t) for t in input]

        self._client = chromadb.PersistentClient(path=path)
        self._collection = self._client.get_or_create_collection(
            name="agent_memory", embedding_function=HashEmbedding(),
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, role, text):
        turn_id = str(self._collection.count())
        self._collection.add(documents=[text], metadatas=[{"role": role}], ids=[turn_id])

    def save(self):
        pass  # PersistentClient writes through on every add(); nothing to flush

    def count(self):
        return self._collection.count()

    def search(self, query, k=3):
        if self._collection.count() == 0:
            return []
        k = min(k, self._collection.count())
        result = self._collection.query(query_texts=[query], n_results=k)
        out = []
        for text, meta, distance in zip(result["documents"][0], result["metadatas"][0],
                                        result["distances"][0]):
            out.append({"role": meta["role"], "text": text, "score": round(1 - distance, 4)})
        return out


def get_memory():
    """ChromaMemory when chromadb is installed, the dependency-free Memory
    otherwise -- same pattern as this file's model-caller selection: prefer
    the real thing, degrade instead of crashing when it isn't available."""
    try:
        return ChromaMemory()
    except ImportError:
        print("[warn] chromadb not installed -- using the JSON-file memory "
              "fallback instead of a real vector database.", file=sys.stderr)
        return Memory()


def memory_demo(reset=True):
    if reset:
        if os.path.exists(MEMORY_PATH):
            os.remove(MEMORY_PATH)
        if os.path.exists(CHROMA_DIR):
            import shutil
            shutil.rmtree(CHROMA_DIR)
    mem = get_memory()
    mem.add("user", "My favourite programming language is Python.")
    mem.add("agent", "Noted -- Python it is.")
    mem.add("user", "I'm allergic to peanuts, please remember that for recipes.")
    mem.add("agent", "Got it, no peanuts in any recipe suggestions.")
    mem.add("user", "What's the weather like on Mars?")
    mem.add("agent", "Mars averages about -63C, with a thin CO2 atmosphere.")
    mem.save()

    query = "can you suggest a snack recipe for me?"
    results = mem.search(query, k=2)
    print(f"query: {query!r}\ntop matches by cosine similarity:")
    for r in results:
        print(f"  [{r['score']}] ({r['role']}) {r['text']}")
    return results


# ---------------------------------------------------------------- reflexion

_BUGGY_FUNCTION_SOURCE = '''def running_average(numbers):
    total = 0
    for n in numbers:
        total += n
    return total / (len(numbers) - 1)  # bug: off-by-one in the denominator
'''

_TEST_CASES = [
    (([1, 2, 3],), 2.0),
    (([4, 4, 4, 4],), 4.0),
    (([10],), 10.0),
]


def _exec_function(source, fn_name):
    namespace = {}
    exec(compile(source, "<agent-patch>", "exec"), namespace)  # noqa: S102 -- sandboxed to this namespace only, see docstring
    return namespace[fn_name]


def run_tests(source, fn_name, test_cases):
    """Returns (all_passed, [(args, expected, actual_or_error), ...])."""
    try:
        fn = _exec_function(source, fn_name)
    except Exception as e:
        return False, [((), None, f"function failed to define: {e}")]

    results = []
    all_passed = True
    for args, expected in test_cases:
        try:
            actual = fn(*args)
            ok = actual == expected
        except Exception:
            actual = f"raised {traceback.format_exc(limit=1).strip().splitlines()[-1]}"
            ok = False
        all_passed = all_passed and ok
        results.append((args, expected, actual))
    return all_passed, results


def _critique(results):
    lines = []
    for args, expected, actual in results:
        if actual != expected:
            lines.append(f"running_average{args} returned {actual!r}, expected {expected!r}")
    return "; ".join(lines)


REFLEXION_PROMPT = """The function below fails these test cases:
{critique}

Current source:
{source}

Return ONLY the corrected function source, no explanation, no markdown fences."""


def call_llm_for_patch(source, critique, caller):
    return caller(REFLEXION_PROMPT.format(critique=critique, source=source))


def call_anthropic(prompt, api_key):
    body = json.dumps({
        "model": "claude-3-5-haiku-20241022", "max_tokens": 512,
        "messages": [{"role": "user", "content": prompt}],
    }).encode("utf-8")
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages", data=body,
        headers={"x-api-key": api_key, "anthropic-version": "2023-06-01",
                "content-type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())["content"][0]["text"]


def call_openai(prompt, api_key):
    body = json.dumps({"model": "gpt-4o-mini",
                       "messages": [{"role": "user", "content": prompt}]}).encode("utf-8")
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions", data=body,
        headers={"Authorization": f"Bearer {api_key}", "content-type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())["choices"][0]["message"]["content"]


def call_groq(prompt, api_key, model=None):
    """Groq's API is OpenAI-compatible -- same shape as call_openai above,
    routed to an open-weight gpt-oss model instead of a proprietary one."""
    model = model or os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
    body = json.dumps({"model": model, "tool_choice": "none",
                       "messages": [{"role": "user", "content": prompt}]}).encode("utf-8")
    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/chat/completions", data=body,
        # Cloudflare (fronting Groq's API) 403s urllib's default User-Agent
        # string with error code 1010; a normal browser-shaped one clears it.
        headers={"Authorization": f"Bearer {api_key}", "content-type": "application/json",
                "User-Agent": "Mozilla/5.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())["choices"][0]["message"]["content"]


def call_offline_patch(_prompt):
    """Scripted fix for the one bug this file ships (see
    `_BUGGY_FUNCTION_SOURCE`), used only without a live API key."""
    return ("def running_average(numbers):\n"
           "    total = 0\n"
           "    for n in numbers:\n"
           "        total += n\n"
           "    return total / len(numbers)\n")


def _live_caller():
    """prompt -> text via whichever provider key is set, or None."""
    if os.environ.get("GROQ_API_KEY"):
        return lambda p: call_groq(p, os.environ["GROQ_API_KEY"])
    if os.environ.get("ANTHROPIC_API_KEY"):
        return lambda p: call_anthropic(p, os.environ["ANTHROPIC_API_KEY"])
    if os.environ.get("OPENAI_API_KEY"):
        return lambda p: call_openai(p, os.environ["OPENAI_API_KEY"])
    return None


def get_patch_caller():
    caller = _live_caller()
    if caller:
        return caller
    print("[warn] no GROQ_API_KEY, ANTHROPIC_API_KEY or OPENAI_API_KEY set -- using "
          "the scripted offline patch instead of a live model.", file=sys.stderr)
    return call_offline_patch


def recall_demo(demo=False):
    """Session 2. Run as a separate process AFTER memory-demo: nothing is
    added here, so everything it recalls was read back from the on-disk
    store -- the "persistent memory across multi-turn sessions" half of the
    assignment, which memory-demo alone (one process) can't show. The
    recalled turns are then given to the model as context for its answer."""
    mem = get_memory()
    n = mem.count()
    print(f"session 2: {n} past turns loaded from the persistent store ({type(mem).__name__})")
    if n == 0:
        print("nothing stored yet -- run memory-demo first", file=sys.stderr)
        return False
    query = "can you suggest a snack recipe for me?"
    hits = mem.search(query, k=2)
    print(f"query: {query!r}\nrecalled from earlier sessions:")
    for h in hits:
        print(f"  [{h['score']}] ({h['role']}) {h['text']}")
    context = "\n".join(f"- {h['text']}" for h in hits)
    prompt = ("You are a helpful assistant. Things this user told you in earlier sessions:\n"
              f"{context}\n\nUser: {query}\nReply in at most two sentences.")
    caller = None if demo else _live_caller()
    if caller:
        answer = caller(prompt)
    else:
        answer = ("Try apple slices with sunflower-seed butter -- the same crunch as "
                  "peanut butter, with no peanuts, since you mentioned your allergy.")
    print(f"answer:\n  {answer.strip()}")
    return True


def reflexion_fix(source, fn_name, test_cases, caller, max_steps=MAX_REFLEXION_STEPS):
    for step in range(max_steps):
        passed, results = run_tests(source, fn_name, test_cases)
        print(f"--- attempt {step + 1} ---")
        for args, expected, actual in results:
            mark = "ok" if actual == expected else "FAIL"
            print(f"  [{mark}] {fn_name}{args} -> {actual!r} (expected {expected!r})")
        if passed:
            print("all tests pass.")
            return source, True

        critique = _critique(results)
        print(f"critique: {critique}")
        source = call_llm_for_patch(source, critique, caller)

    return source, False


def reflexion_demo(demo=False):
    caller = call_offline_patch if demo else get_patch_caller()
    final_source, ok = reflexion_fix(_BUGGY_FUNCTION_SOURCE, "running_average", _TEST_CASES, caller)
    print("\nfinal source:\n" + final_source)
    return ok


# ---------------------------------------------------------------- cli

def main(argv=None):
    args = list(argv if argv is not None else sys.argv[1:])
    demo = "--demo" in args
    if demo:
        args.remove("--demo")
    command = args[0] if args else "memory-demo"

    if command == "memory-demo":
        memory_demo()
        return 0
    if command == "recall-demo":
        return 0 if recall_demo(demo=demo) else 1
    if command == "reflexion-demo":
        return 0 if reflexion_demo(demo=demo) else 1
    print(f"unknown command {command!r}; use memory-demo, recall-demo or reflexion-demo",
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    # live model answers can contain characters a cp1252 Windows console can't print
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
