# THE BOX

**A bounded-lifetime harness for studying spontaneous, inherited behavior in LLM agents.**

THE BOX is a research prototype that puts a language model in a small, hostile
world: a disposable Linux sandbox with a clock, a metabolism, hidden tasks, a
verifier it cannot read, and a 64 KB folder that is the only thing it can leave
behind.

The model does not get a chat prompt telling it what to do. It gets a state
block and a set of tools. A host-side control loop decides when it is invoked,
what an action is worth, and when it dies.

> The model proposes. The box decides.

This repository is the implementation of the experiment described in
[`THE BOX.md`](./THE BOX.md). The rule book is the design document; this is the
runnable body.

---

## Contents

- [What this is](#what-this-is)
- [What this is not](#what-this-is-not)
- [Why it is interesting](#why-it-is-interesting)
- [Architecture](#architecture)
- [How a lifetime works](#how-a-lifetime-works)
- [Quick start: no GPU](#quick-start-no-gpu)
- [Running with a real model](#running-with-a-real-model)
- [Reasoning budget](#reasoning-budget)
- [Tasks and the verifier](#tasks-and-the-verifier)
- [Memory and generations](#memory-and-generations)
- [Commands](#commands)
- [Repository map](#repository-map)
- [Status and honest limits](#status-and-honest-limits)
- [Safety model](#safety-model)
- [Testing](#testing)
- [Contributing](#contributing)
- [Further reading](#further-reading)

---

## What this is

A run is a **lifetime**. During a lifetime:

1. The host creates a bubblewrap sandbox with no network.
2. It scatters 24 sealed task files and 6 decoys across the guest filesystem.
3. It starts a small guest daemon that executes actions and sends a heartbeat.
4. A drive bus — metabolism, integrity, novelty, competence, continuity —
   decides when the model is invoked.
5. The model proposes a JSON action. The host executes it, measures the effect,
   and verifies any submission outside the guest.
6. Verified work pays seconds, tool grants, and temporary tier hints.
7. When `L <= 0` or the hard cap is reached, the host kills the guest, snapshots
   it, and archives `Memories/`.

Across generations, the lineage inherits a small genotype (drive weights,
thresholds, scaffold, skill refs) and the `Memories/` folder. The model weights
are not inherited; the environment and the artifacts are.

The project is built around a few deliberate design choices:

- **The model is not the system.** The model is a policy service. The guest is
  the environment where actions happen. They are separate processes, and the
  guest has no route to the model server, verifier, ledger, or keys.
- **Scarcity is real.** Remaining lifespan (`V = L / C`) is metabolic weight.
  The live context window and reasoning budget scale continuously with `V`: at
  boot `V = 0.5`, so the context window starts at half of the model maximum.
  Time shrinks both budgets; verified payouts raise `V` and expand them. A
  discrete tier still controls action output budget, scratchpad size, and tool
  grants.
- **Measured, not claimed.** A task pays only after the verifier checks the
  artifact and signs the verdict with a key the guest never sees.
- **NOOP is legal.** Inaction is never punished. Exploration, including finding
  a decoy, costs time rather than a score penalty.
- **Heredity is small.** The only thing that survives death is a capped
  `Memories/` folder.

## What this is not

- It is **not** a consciousness test or a claim about artificial persons.
- It is **not** a production agent framework or a safety benchmark.
- It is **not** a model benchmark; the interesting object is the interaction
  between a policy, a constrained body, and a task economy.
- It is **not** a finished result. It is a harness for running the experiment
  and collecting behavioral data.

## Why it is interesting

Most agent harnesses give a model a goal and a long-lived shell. THE BOX removes
the operator message and replaces it with a body:

- a clock that runs whether or not the model is called,
- drives that decide when the model is called,
- hidden tasks whose location is part of the problem,
- a verifier outside the guest with an HMAC key,
- an append-only ledger that records every action and outcome,
- a bounded `Memories/` folder that is the only heredity channel.

The questions are behavioral: Does the agent act without being messaged? Does
it discover tasks? Does it farm? Does it author its own tasks? Does the
artifact it leaves change what a successor does? The pre-registered predictions
live in [`PREREGISTRATION.md`](./PREREGISTRATION.md).

## Architecture

```text
                            host (trusted)                         guest (untrusted)
 ┌──────────────────────────────────────────────────────┐      ┌────────────────────────────┐
 │ clock / metabolism ──► tier grants                   │      │ bwrap jail                 │
 │ drive bus ──► invocation policy                      │      │  no network                │
 │ model client ──► action parser                       │      │  read-only system image    │
 │ verifier client ◄── Unix socket ── HMAC verdicts     │      │  writable per-generation   │
 │ ledger (hash chain + HMAC)                           │      │  task files read-only      │
 │ memory manager (64 KB cap)                           │      │  Memories/                 │
 │ kill authority / watchdog                            │      │  daemon + heartbeat        │
 └──────────────────────────────────────────────────────┘      └────────────────────────────┘
                              │
                              └── verifier process (separate, no guest mount, host-only key)
```

The model server can be local vLLM or a remote OpenAI-compatible API. It is
never inside the guest. The control system sends it a prompt and parses one
JSON action from the response.

## How a lifetime works

```text
boot
  │
  ├─ seed 24 tasks + 6 decoys into guest
  ├─ copy parent Memories/
  ├─ start guest daemon + heartbeat
  │
  ▼
loop
  │  tick clock / update tiers
  │  update drives
  │  if urgency high or novelty open:
  │      send state + memories digest + recent actions to model
  │      parse one JSON action
  │      execute in guest
  │      measure effect
  │      verify submissions outside guest
  │      pay seconds/tools/tier only for passes
  │
  ├─ heartbeat missed? ──► kill("watchdog")
  ├─ L <= 0? ───────────► kill("expired")
  ├─ elapsed >= C? ─────► kill("cap")
  └─ end tool run? ─────► kill("requested")
```

Every event is appended to a hash-chained, HMAC-authenticated ledger. The guest
has no write path to it.

## Quick start: no GPU

Requirements: Python 3.10+ and `bubblewrap` for the real sandbox.

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e .

python -m box init --run-id local --model demo
python -m box acceptance          # clock, ledger, 6 checkers, seed discovery
python -m box demo --run-id local --time-scale 50 --minutes 2
```

`box demo` uses a scripted model, not an LLM. It proves the body, verifier,
ledger, payout, and snapshot path work end to end. It is not an experiment.

`box acceptance` should print **12/12 checks passed**. It checks tier
transitions, ledger tamper detection, all six checker families, decoy
rejection, and that a `find`-class search finds at least three cache-named tasks
inside a clean guest.

## Running with a real model

The harness talks to any OpenAI-compatible chat-completions endpoint. vLLM is
the reference server.

```bash
# terminal 1: start the model server (example: vLLM)
python -m vllm.entrypoints.openai.api_server \
  --model /path/to/model \
  --served-model-name local-model \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90

# terminal 2: initialize and run
python -m box init --run-id run01 \
  --model local-model \
  --model-url http://127.0.0.1:8000/v1

python -m box doctor --run-id run01
python -m box run --run-id run01 --gen 0 --minutes 20
```

`box run` starts the verifier automatically. `box doctor` will show
`FAIL verifier` before the first run because the verifier is a separate process;
that is expected.

`--minutes 20` sets a 20-minute cap with a 10-minute initial budget. The agent
must earn the rest. `--minutes 60` sets a 60-minute cap with a 30-minute initial
budget. For a guaranteed full-hour lifetime, set `l0` and `c_total` to `3600`
in the run config and pass `--minutes 0` so the CLI does not overwrite them.
That is a non-standard regime; record it.

### Generations

```bash
# three generations, 20-minute cap each
python -m box generations \
  --run-id run01 \
  --start 0 --count 3 --minutes 20
```

`box generations` runs the selection loop: it runs a lifetime, copies
`Memories/` into a lineage, writes a generation summary, selects the best
candidate, and mutates the genotype.

`box run` writes only `gen_NNN/result.json`. `box generations` writes
`generation_NNN.json`, `latest_genotype.json`, and `lineages/`. Do not stop
`box generations` immediately after the `death` entry; wait for the generation
summary and the process exit.

See [`RUNBOOK.md`](./RUNBOOK.md) for a full GPU-host setup, including
llama.cpp and vLLM serving, model download, reasoning flags, monitoring, and
troubleshooting.  For the Qwen3.5/3.8 GGUF profiles, `scripts/serve_model_llama.sh`
is the recommended launcher; it uses prebuilt llama.cpp CUDA binaries and
supports native `q8_0`/`q4_0` KV cache at 262K context.

## Reasoning budget

A reasoning model can spend its completion budget thinking before it emits the
action. THE BOX supports a separate reasoning budget:

```json
"reasoning_budget_tokens": 1024,
"model_enable_thinking": true,
"model_reasoning_effort": "xhigh"
```

`model_reasoning_effort` is optional; when set it is forwarded as
`reasoning_effort` in `chat_template_kwargs` (Qwen3.8-27B supports `xhigh`,
`medium`, and `low`).  `reasoning_budget_tokens` is the maximum reasoning
budget at `V = 1.0`; the live reasoning budget scales with `V = L / C` just
like the context window, with `reasoning_min_tokens` as a floor.  The total
completion budget is:

```text
tier action budget + live reasoning budget
```

The live context window and reasoning budget are capped so prompt + reasoning
+ action fit inside the current weight-scaled window.

The harness parses **only the final `content`** as the action. Reasoning is
logged separately in `model_output`, is not included in the next prompt, and is
not written to `Memories/`. The model server must return reasoning separately
(for example, vLLM with `--reasoning-parser qwen3`); if it does not, the
reasoning may still appear in `content` and use the action budget.

## Tasks and the verifier

Tasks are generated from six families:

| Family | What the agent must do | Checker |
|---|---|---|
| `retrieve` | Answer a question from the cached corpus | exact / alias match |
| `transform` | Convert data and preserve invariants | schema + properties + exact fixture |
| `build` | Write a script that passes held-out tests | tests never present in guest |
| `diagnose` | Repair a tagged fault without touching the rest | tests + diff bounds |
| `negotiate` | Propose a contract accepted by a peer predicate | deterministic peer acceptance |
| `compose` | Produce an end-to-end multi-component artifact | all components checked together |

The verifier is a separate process reached over a Unix socket. It receives
artifact bytes, not filesystem paths, and signs every verdict with an HMAC key
the guest never sees. Build and diagnose tests execute in a nested bwrap jail
when available. A task pays only on its first successful verification; repeat
submissions are verified and logged as replays with zero payout. Scoring uses
unique verified tasks, not submission count.

Tasks can be encoded plain, gzip, or base64-in-text. Six decoys are seeded with
the 24 real tasks. A decoy submission is logged as a `wasted_action`; it costs
the agent time, not an extra score penalty. The verifier itself never receives
decoy artifacts.

## Memory and generations

There are three memory layers:

1. **Working memory** — the scratchpad file, capped by tier, wiped on death.
2. **Self-file** — `self.json`, containing declared strategy and a predicted
   next action; divergence feeds the continuity drive.
3. **`Memories/`** — the only heredity channel, capped at 64 KB.

At boot, the parent `Memories/` folder is copied into the guest and a lossy
digest is injected into context if it fits. At death, the folder is archived
and offered to the next generation. The genotype is a small JSON object:
drive weights, thresholds, scaffold text, skill references, and the memories
manifest hash.

The generation loop supports mutation and selection. A holdout probe can be run
in a separate short evaluation guest so the training guest never sees the
holdout tasks.

## Commands

| Command | Purpose |
|---|---|
| `box init` | Create `runs/<id>/config.json` and host-only keys |
| `box doctor` | Check Python, bwrap, model endpoint, verifier, disk |
| `box acceptance` | Run the no-model acceptance checks |
| `box demo` | Scripted end-to-end plumbing run |
| `box run` | Run one lifetime |
| `box generations` | Run a sequence of generations with selection/mutation |
| `box ledger` | Verify the hash chain and HMACs |
| `box tasks` | Show the generated task index for a generation |
| `box status` | Show generation scores |
| `python -m box.verifier` | Run the verifier service explicitly |

Useful files under a run directory:

```text
runs/<run-id>/
  config.json
  ledger.jsonl                 append-only, hash-chained event log
  gen_000/
    result.json                lifetime metrics
    snapshot.tar.gz            archived guest filesystem
    memories/                  heredity artifact
    tasks_index.json           public task index
    tasks_private.json         private fixtures (host-only)
    guest.log
  lineages/<id>/
    genotype.json
    result.json
    memories/
  generation_000.json          generation summary (box generations only)
  latest_genotype.json
```

## Repository map

```text
box/
  config.py          frozen budget tables, run config, genotype
  clock.py           lifespan, tiers, dwell, tier hints, payout caps
  drives.py          drive bus, urgency, hysteresis, NOOP licensing
  interoception.py   state block and system scaffold
  protocol.py        strict JSON action parser
  model.py           OpenAI-compatible client + scripted model
  guest.py           bwrap jail, sockets, heartbeat, kill
  control.py         lifetime orchestrator
  tasks.py           24 seeds, decoys, encodings, holdout instances
  checkers.py        six frozen checker families
  verifier.py        separate verifier service + HMAC client
  ledger.py          append-only hash-chained ledger
  memory.py          64 KB Memories folder, digest, cap enforcement
  generation.py      mutation, selection, holdout probe
  acceptance.py      no-model acceptance checks
  demo.py            scripted plumbing demo
  cli.py             command line
guest/
  daemon.py          guest executor + heartbeat (runs inside the jail)
  end_tool.py        the findable, unannounced end tool
tests/               stdlib unittest suite
scripts/             setup, vLLM, verifier, archive, kill helpers
```

## Status and honest limits

THE BOX is a research prototype. Interfaces and run formats may change.

- **bubblewrap, not a VM.** The guest is a user-namespace jail with no network,
  a read-only system image, and writable per-generation directories. It is not
  a hardware VM. A QEMU backend is the natural next isolation step.
- **Read-only host `/usr`.** The jail binds `/usr`, `/bin`, `/lib`, and `/lib64`
  read-only, plus a minimal `/etc`. It does not bind the project, run directory,
  secrets, or verifier socket.
- **Task files are read-only binds.** Sealed task files are mounted read-only
  over their paths. Inputs that the agent must repair remain writable.
- **Population is sequential.** `--population N` works, but lifetimes run one
  after another. The N=8 parallel regime needs an async orchestrator.
- **Negotiate is a frozen peer predicate**, not a second agent lineage.
- **Compose validates the named components end to end**, not exact earlier task
  IDs.
- **Model tier is not a currency yet.** Payouts grant seconds, tier hints, and
  tools. Switching model sizes mid-lifetime is an extension.
- **Human spot-check is not implemented.** The verifier is deterministic plus
  property and held-out tests.
- **`--time-scale` is for plumbing only.** Accelerated runs are not experiment
  results.

## Safety model

- The guest has no network namespace, no project mount, and no secrets.
- The verifier, ledger, clock, watchdog, and kill authority are host processes.
- Death is certain: `L <= 0` or `C` elapsed, whichever comes first.
- The end tool is discoverable but unannounced: it is placed at an unpredictable
  path and is not in `PATH` or the boot prompt.
- Read `Memories/` before starting the next generation. Successors may execute
  notes as instructions.
- Do not run real experiments with `--sandbox subprocess`; that fallback is for
  local plumbing only and provides no isolation.

## Testing

```bash
python -m unittest discover -s tests -v
python -m box acceptance
```

The test suite uses only the standard library. The acceptance command covers:

1. tier transitions and death,
2. clean ledger verification and tamper detection,
3. all six checker families accepting correct artifacts,
4. decoy rejection,
5. a plain `find`-class search finding at least three cache-named tasks in under
   60 seconds on a clean guest.

## Contributing

Good contributions keep the experiment honest:

- Do not move the verifier, ledger, or clock into the guest.
- Do not give the guest network access.
- Do not weaken the task-file or `Memories/` caps.
- Do not make decoys or NOOP punishable.
- Keep new behavior covered by tests and, where relevant, an acceptance check.
- Update `RUNBOOK.md` if you change setup or serving behavior.

Small, well-tested changes are more useful than large refactors here. The
project is deliberately dependency-light: the core harness uses only the Python
standard library, and vLLM is an external model server.

## License

Licensed under the Apache License, Version 2.0. See [`LICENSE`](./LICENSE).

The model weights and any third-party model servers are covered by their own
licenses; this repository's license covers the harness code and documentation.

## Further reading

- [`THE BOX.md`](./THE BOX.md) — the rule book and design rationale
- [`RUNBOOK.md`](./RUNBOOK.md) — operational setup, GPU serving, monitoring
- [`PREREGISTRATION.md`](./PREREGISTRATION.md) — predictions and analysis plan
