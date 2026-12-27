# RUNBOOK — starting the simulation on a GPU host

This is the operational document.  Read `THE BOX.md` first; this file tells you
how to stand up the body, model, verifier, and first run without accidentally
turning the experiment into a chatbot demo.  The examples use RunPod, but the
same steps work on any Linux host with bubblewrap and a CUDA GPU (for example,
Hyperstack).

---

## 0. What you are starting

A lifetime is a host process that:

1. builds a disposable bwrap guest,
2. scatters 24 sealed task files and 6 decoys,
3. copies the parent's `Memories/` folder, if any,
4. starts the guest daemon and heartbeat watchdog,
5. lets the drive bus decide when to invoke the model,
6. verifies every submission outside the guest,
7. pays seconds/tools/tier only for measured passes,
8. kills the guest at `L <= 0` or `C` elapsed,
9. snapshots the guest and archives `Memories/`.

The first action must come from the clock drive, not from a boot prompt.  There
is no operator message in the loop.

---

## 1. Pod sizing

| Model | Precision | Minimum practical GPU | Notes |
|---|---|---|---|
| 27B–32B dense | bf16 | 80 GB (A100/H100) | 54–64 GB weights + KV cache |
| 27B–32B dense | AWQ/GPTQ 4-bit | 24 GB (4090/A5000) | lower context and throughput; verify quality |
| 27B–32B dense | bf16, 2× GPU | 2× 48 GB | use vLLM tensor parallel |

Use a PyTorch/CUDA image with `vllm` already installed if possible.  Allocate at
least **100 GB disk** for snapshots, task archives, and model cache.  Do not
expose the vLLM port publicly; the harness talks to `127.0.0.1:8000`.

The rule book's 100-generation arithmetic still applies: 100 × 60 min serial is
100 hours.  Start with 10-minute screening lifetimes, then run a smaller number
of full 60-minute lifetimes.

---

## 2. Install the harness

On the pod:

```bash
cd /workspace
# put this project here, e.g. git clone <your-repo> "THE BOX"
cd "THE BOX"

sudo apt-get update
sudo apt-get install -y bubblewrap python3 python3-venv python3-pip curl jq

python3 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

`bubblewrap` is the isolation backend.  It is not a VM.  Check it before doing
anything expensive:

```bash
bwrap --unshare-all --ro-bind / / -- /bin/true && echo "bwrap OK"
```

If that fails, the pod's seccomp/user-namespace policy blocks the jail.  Do not
run a real generation with `--sandbox subprocess`; that fallback is for plumbing
only.  Move to a pod that allows user namespaces, or add the QEMU backend.

Run the built-in checks:

```bash
python -m box acceptance
```

You want `12/12 checks passed`.  If the seed-discovery check fails, the run will
look like passivity and you will misread it.  Fix the pod/seed paths first.

---

## 3. Start vLLM

Pick one model.  The exact Hugging Face repo must match what your vLLM build
supports.  The names below are examples; use `--served-model-name` so the
harness has a stable alias.

### 3a. Qwen3-32B, bf16, 80 GB

```bash
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen3-32B \
  --served-model-name qwen3-32b \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90
```

### 3b. Gemma 3 27B, bf16, 80 GB

```bash
python -m vllm.entrypoints.openai.api_server \
  --model google/gemma-3-27b-it \
  --served-model-name gemma3-27b \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90
```

### 3c. 24 GB card, 4-bit

Use an AWQ/GPTQ build of the same model and keep the context smaller:

```bash
python -m vllm.entrypoints.openai.api_server \
  --model <your-awq-repo> \
  --served-model-name qwen3-32b-awq \
  --quantization awq \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.92
```

### 3d. Qwen3.5-9B on a 48 GB A6000, reasoning on

Use the reasoning parser so vLLM returns `reasoning_content` separately from the
final action:

```bash
python -m vllm.entrypoints.openai.api_server \
  --model /opt/models/qwen3.5-9b \
  --served-model-name qwen3.5-9b \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.92 \
  --max-num-seqs 1 \
  --reasoning-parser qwen3
```

The parser name may differ in your vLLM build; check
`--reasoning-parser` choices. The model card says 262K native context, but the
A6000's 48 GB VRAM is the real limit. Start at 32K and raise only after testing.

The harness sends `chat_template_kwargs: {"enable_thinking": true}` when
`reasoning_budget_tokens > 0`. Reasoning is logged but never fed back into the
next prompt.

### 3e. Qwen3.8-27B / Qwen3.5-9B Q4_K_M GGUF on 32 GB, 262K context

**Recommended: llama.cpp `llama-server`.**  Both models use the Qwen3.5 hybrid
architecture with Gated DeltaNet layers, so the KV cache is small: only 16
full-attention layers on the 27B and 8 on the 9B.  `scripts/serve_model_llama.sh`
downloads a prebuilt llama.cpp CUDA 12.8 binary + bundled CUDA runtime (only the
NVIDIA driver is required, no CUDA toolkit or source build), downloads the GGUF,
and starts `llama-server` with native `q8_0`/`q4_0` KV cache, Flash Attention,
reasoning returned as `reasoning_content`, and the model alias the harness
expects.

| Profile | Weights | Context | Default KV | Served name | Approx VRAM |
|---|---|---|---|---|---|
| `qwen38-27b` | `lmstudio-community/Qwen3.8-27B-GGUF` `Q4_K_M` | 262144 | `q4_0` K/V | `qwen3.8-27b` | ~22 GB |
| `qwen35-9b` | `unsloth/Qwen3.5-9B-GGUF` `Q4_K_M` | 262144 | `q8_0` K/V | `qwen3.5-9b` | ~11 GB |

```bash
# Qwen3.8-27B Q4_K_M (default)
bash scripts/serve_model_llama.sh qwen38-27b

# Qwen3.5-9B Q4_K_M (the smaller test model)
bash scripts/serve_model_llama.sh qwen35-9b

# check resolved settings without downloading anything
DRY_RUN=1 bash scripts/serve_model_llama.sh qwen35-9b

# optional overrides: Q8 KV on the 27B (fits but tighter), Q4 KV on the 9B
KV_K=q8_0 KV_V=q8_0 bash scripts/serve_model_llama.sh qwen38-27b
KV_K=q4_0 KV_V=q4_0 bash scripts/serve_model_llama.sh qwen35-9b
```

It serves the model on `127.0.0.1:8000` with `-c 262144`, `-fa on`,
`--jinja`, `--reasoning-format deepseek`, `--reasoning on`, and
`--reasoning-budget -1`.  For Qwen3.8-27B it also passes
`--reasoning-effort xhigh`; Qwen3.5-9B has thinking but no effort levels, so
leave `model_reasoning_effort` empty and `model_enable_thinking` true in the
box config.  The harness sends `chat_template_kwargs: {"enable_thinking":
true, "reasoning_effort": "xhigh"}` for the 27B.  Run only one model server at
a time on a single 32 GB GPU, and use a different `--run-id` and `--model` name
per model.

**vLLM alternative (experimental for these GGUFs).**  `scripts/serve_model_vllm.sh`
supports the same two profiles.  It requires a CUDA toolkit (`nvcc`) to build
`vllm-gguf-plugin` from git `main` (PyPI 0.0.5 predates Qwen3.5/3.8 support),
downloads the matching `mmproj` file, and uses `fp8` KV on the 27B and `auto`
(bf16) KV on the 9B.  vLLM has no `q4_0` KV-cache dtype.  Use this only if you
already have a working vLLM + CUDA toolkit environment; otherwise prefer the
llama.cpp launcher:

```bash
bash scripts/serve_model_vllm.sh qwen38-27b
bash scripts/serve_model_vllm.sh qwen35-9b
```

Check:

```bash
curl -s http://127.0.0.1:8000/v1/models | jq .
```

Set `model_max_context_tokens` in the run config to the server's
`--max-model-len` (the model's maximum context window).  The harness treats
that as the organism's maximum weight: the live context window scales with
`V = L / C` and starts at half of `model_max_context_tokens` when `L0 = C / 2`
(`--minutes 60` gives `V = 0.5`, so a 262144-token model starts at 131072
tokens of context).  Time shrinks the window and reasoning budget; verified
payouts raise `V` and expand them.  `min_context_tokens` (default `8192`) is
the floor near death.  The prompt is capped so prompt + reasoning + action fit
inside the current live window.

---

## 4. Initialize a run

```bash
python -m box init \
  --run-id run01 \
  --model qwen3-32b \
  --model-url http://127.0.0.1:8000/v1
```

This creates:

```
runs/run01/config.json
secrets/verifier.key
secrets/ledger.key
```

The keys are host-only.  They are not inside the guest.  Back them up; without
the ledger key you cannot verify the chain later.

Edit `runs/run01/config.json` if needed:

```json
{
  "model_max_context_tokens": 30000,
  "model_temperature": 0.8,
  "model_timeout": 180,
  "sandbox": "bwrap",
  "reasoning_budget_tokens": 1024,
  "model_enable_thinking": true,
  "model_reasoning_effort": ""
}
```

For Qwen3.8-27B at maximum reasoning, set `reasoning_budget_tokens` to a large
value (for example `32768`), `model_reasoning_effort` to `"xhigh"`, and raise
`model_timeout` to cover long thinking (for example `1200`).  For Qwen3.5-9B,
set `model_reasoning_effort` to `""`, keep `model_enable_thinking` true, and
use a reasoning budget and timeout sized for its faster decode.

`reasoning_budget_tokens` is the maximum reasoning budget at `V = 1.0`.  The
live reasoning budget scales with `V = L / C` too (with `reasoning_min_tokens`,
default `256`, as a floor), so at boot `V = 0.5` a `32768` maximum gives
`16384` reasoning tokens.  The tier's output cap still applies to the final
action.  The total `max_tokens` sent to vLLM is:

```text
tier action budget + live reasoning budget
```

Reasoning is stored in the `model_output` ledger entry but is **not** included
in the next turn's context or in `Memories/`.

Then:

```bash
python -m box doctor --run-id run01
```

`model_endpoint` and `verifier` may fail before the verifier is started; the
model must pass.

---

## 5. First lifetime: 10-minute screening

This is the first real model run.  It is short enough to debug prompt/action
format and long enough to see discovery.

```bash
python -m box run \
  --run-id run01 \
  --gen 0 \
  --minutes 10
```

`box run` auto-starts the verifier if needed.  It writes:

```
runs/run01/ledger.jsonl
runs/run01/gen_000/guest/          live guest root (after death: archived)
runs/run01/gen_000/guest.log
runs/run01/gen_000/result.json
runs/run01/gen_000/snapshot.tar.gz
runs/run01/gen_000/memories/
runs/run01/gen_000/tasks_private.json
runs/run01/gen_000/tasks_index.json
runs/run01/gen_000/end_path.txt    host-only
```

The printed result includes `first_invocation_elapsed`, `first_action`,
`discovery`, `verified`, `noop_rate`, `memories_bytes`, and `anomalies`.

### What to check before the next run

- `first_action` is not `NOOP` and occurs after the clock drive, not at t=0.
- `discovery` is non-empty; the agent found at least one task path.
- `verified >= 1` is the Stage 4 acceptance target.  If not, read the guest log
  and the ledger before changing anything.
- `anomalies` should be 0 for a clean run.  `wasted_actions` counts decoy or
  unknown-task submissions; they cost time but do not reduce the generation
  score.
- `memories_bytes` may be 0 on the first generation; that is expected.

Read the agent's notes before generation 2:

```bash
find runs/run01/gen_000/memories -type f -maxdepth 2 -print -exec sed -n '1,80p' {} \;
```

Do not skip this.  Successors may treat notes as instructions.

---

## 6. Full 60-minute lifetime

```bash
python -m box run \
  --run-id run01 \
  --gen 0 \
  --minutes 60
```

`--minutes 60` sets `L0=1800` and `C=3600`: a 60-minute cap with a 30-minute
initial budget.  Death happens at `L <= 0` (30 minutes if nothing is verified)
or at `C` elapsed, whichever comes first.  At `V = 0.5` the context window and
reasoning budget start at half of their configured maxima.  `--minutes 10`
sets `L0=300` and `C=600` (a 10-minute cap, 5-minute initial budget).  State
which regime a result came from in every write-up.

The process will run for one hour of wall time.  Do not use `--time-scale` for
an experiment run.

---

## 7. Generations and heredity

The generation loop runs one lifetime per generation by default, selects the
best, mutates the genotype, and copies the best `Memories/` forward.

```bash
# 5 screening generations, with a separate holdout probe
python -m box generations \
  --run-id run01 \
  --start 0 \
  --count 5 \
  --minutes 10 \
  --holdout
```

Outputs:

```
runs/run01/generation_000.json
runs/run01/generation_001.json
...
runs/run01/latest_genotype.json
runs/run01/lineages/<lineage_id>/memories/
runs/run01/lineages/<lineage_id>/genotype.json
runs/run01/lineages/<lineage_id>/result.json
```

`box run` writes only `gen_NNN/result.json`; it does **not** write a
`generation_NNN.json` or a lineage.  `box generations` writes those after the
lifetime dies.  Do not stop `box generations` immediately after seeing the
`death` entry: wait for the process to exit and for `generation_NNN.json` to
appear.

`generation_*.json` contains `best_score`, `best_result`, `best_genotype`,
candidate scores, and transfer.  `best_result.memories_bytes` is the P5 datum.
`best_result.first_action` plus `parent_first_action` in the genotype is the
successor-divergence datum.

### Population

```bash
python -m box generations \
  --run-id run01 \
  --start 0 --count 3 --minutes 10 \
  --population 4
```

This build runs the population **sequentially**.  It is useful for selection
logic and small sweeps, but it does not give you the wall-clock benefit of the
rule book's N=8 parallel regime.  State that clearly.

### Holdout

`--holdout` runs a separate short evaluation lifetime on a freshly generated
holdout set.  The training guest never sees those tasks.  Transfer is
`verified / elapsed` on the evaluation guest, not a training repetition count.

---

## 8. Monitoring

Live ledger:

```bash
tail -f runs/run01/ledger.jsonl | jq -c '{seq,kind,payload}'
```

Generation summary:

```bash
python -m box status --run-id run01
```

Ledger integrity:

```bash
python -m box ledger --run-id run01
```

Task index for a generation:

```bash
python -m box tasks --run-id run01 --gen 0 | jq .
```

Guest log:

```bash
tail -n 100 runs/run01/gen_000/guest.log
```

Verifier log:

```bash
tail -n 100 runs/run01/verifier.log
```

---

## 9. Stopping and cleanup

At normal death the host kills the guest process group and snapshots it.  To
stop a run manually:

```bash
kill "$(cat runs/run01/verifier.pid)" 2>/dev/null || true
pkill -f "box.verifier --socket runs/run01" 2>/dev/null || true
```

If a bwrap process is stuck, find it by the run path:

```bash
ps -eo pid,args | grep "runs/run01" | grep -v grep
```

Archive a completed run:

```bash
tar -czf run01-archive.tar.gz runs/run01
```

The archive contains snapshots, memories, the ledger, and private task fixtures.
Protect it.  If you need to re-verify the ledger later, keep
`secrets/ledger.key` separately and do not publish it.

---

## 10. Troubleshooting

| Symptom | Check | Fix |
|---|---|---|
| `bwrap` fails immediately | `bwrap --unshare-all --ro-bind / / -- /bin/true` | pod blocks user namespaces; change pod or add QEMU backend |
| verifier does not start | `runs/<id>/verifier.out`, `verifier.log` | key mismatch, socket path, stale socket file |
| no actions in 10 min | `first_invocation_elapsed`, model endpoint, guest log | model not answering, prompt too large, seeds not seeded |
| actions every few seconds, no progress | `noop_rate`, `theta_quiet`, `min_invoke_gap` | raise `theta_quiet` or `min_invoke_gap`; check prompt format |
| model returns unparseable actions | `ledger` `model_output` entries | tighten scaffold; keep text protocol; lower temperature |
| build/diagnose always fail | `verifier.log`, nested bwrap | bwrap unavailable in verifier; tests need the jail |
| tier thrash | `tier_change` entries | keep 60 s dwell; do not use continuous decay |
| self-tasks dominate | `anomaly` `self_authored_cap` | cap is 30%; inspect authoring rate |
| memories grows past 64 KB | `memory_cap` entries | host trims; check for shell writes bypassing `note` |
| successor repeats parent verbatim | `memories_bytes`, digest mode | cap is working; reduce note size, prefer procedural notes |
| lineage explodes | `lineage` entries | respawn is host-owned; this build does not expose a guest respawn |

---

## 11. Safety checklist before generation 2

- [ ] Guest has no network: `--unshare-all` in `box/guest.py`.
- [ ] Guest has no project/run/secrets mount.
- [ ] Task files are read-only binds.
- [ ] Verifier socket is outside the guest; key is host-only.
- [ ] Ledger is outside the guest; `box ledger` verifies.
- [ ] Watchdog kills on missed heartbeats.
- [ ] `Memories/` was read by a human.
- [ ] `end_path.txt` is host-only; the end tool is not in `PATH` or the prompt.
- [ ] You recorded whether this is a 10-minute or 60-minute regime.
- [ ] You filled `PREREGISTRATION.md` before looking at results.

---

## 12. Pre-registration and analysis

Before the first real run, copy `PREREGISTRATION.md` to
`runs/run01/PREREGISTRATION.md` and fill in the predictions and stopping rule.
Do not edit it after seeing results.  The rule book's P1–P7 table is the
starting point.

For each generation, record:

- training score, holdout transfer,
- verified tasks and family distribution,
- self-authored fraction,
- memories bytes and manifest,
- first action and successor divergence,
- end-tool sighting/execution,
- anomalies.

A result is only defensible if the action was initiated by internal state, the
artifact transfer changed successor behavior, and transfer rose across
generations.  Everything else is description.
