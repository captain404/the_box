"""Command line entry point."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .acceptance import run_acceptance
from .config import BoxConfig, default_genotype, load_genotype
from .control import Lifetime
from .demo import run_demo
from .generation import run_generation
from .ledger import (
    Ledger,
    ensure_key,
    summarize,
    verify_ledger,
    verify_ledger_hash_chain,
)
from .model import ModelClient
from .util import (
    ensure_dir,
    free_port,
    read_json,
    read_jsonl,
    tail_file,
    which,
    write_json,
)
from .verifier import VerifierClient


ROOT = Path(__file__).resolve().parent.parent


def _config_path(run_id: str) -> Path:
    return Path("runs") / run_id / "config.json"


def _load_cfg(args: argparse.Namespace) -> BoxConfig:
    path = Path(args.config) if getattr(args, "config", None) else _config_path(args.run_id)
    cfg = BoxConfig.load(path if path.exists() else None)
    if getattr(args, "run_id", None):
        cfg.run_id = args.run_id
    if getattr(args, "model", None):
        cfg.model_name = args.model
    if getattr(args, "model_url", None):
        cfg.model_base_url = args.model_url
    if getattr(args, "sandbox", None):
        cfg.sandbox = args.sandbox
    if getattr(args, "time_scale", None) is not None:
        cfg.time_scale = float(args.time_scale)
    if getattr(args, "population", None) is not None:
        cfg.population = int(args.population)
    if getattr(args, "minutes", None):
        total = int(float(args.minutes) * 60)
        cfg.c_total = total
        cfg.l0 = max(60, total // 2)
    if getattr(args, "holdout", None) is not None:
        cfg.holdout_enabled = bool(args.holdout)
    if not cfg.run_dir or cfg.run_dir == "":
        cfg.run_dir = str(Path("runs") / cfg.run_id)
    return cfg


def _keys(cfg: BoxConfig) -> tuple[bytes, bytes]:
    return ensure_key(cfg.verifier_key_file), ensure_key(cfg.ledger_key_file)


def _start_verifier(cfg: BoxConfig, key_file: str) -> VerifierClient:
    socket_path = cfg.verifier_socket_path()
    key = bytes.fromhex(Path(key_file).read_text(encoding="utf-8").strip())
    client = VerifierClient(socket_path, key)
    if client.ping():
        return client
    ensure_dir(cfg.run_path)
    log_path = cfg.run_path / "verifier.log"
    out_path = cfg.run_path / "verifier.out"
    env = dict(os.environ)
    env["BOX_HMAC_KEY"] = Path(key_file).read_text(encoding="utf-8").strip()
    out = open(out_path, "ab")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "box.verifier",
            "--socket",
            str(socket_path),
            "--key-file",
            str(key_file),
            "--log",
            str(log_path),
        ],
        cwd=str(ROOT),
        stdout=out,
        stderr=out,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
        env=env,
    )
    (cfg.run_path / "verifier.pid").write_text(str(proc.pid), encoding="utf-8")
    deadline = time.time() + 20
    while time.time() < deadline:
        if client.ping():
            return client
        time.sleep(0.25)
    raise RuntimeError(
        f"verifier did not start; see {out_path}\n{tail_file(out_path, 40)}"
    )


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------


def cmd_init(args: argparse.Namespace) -> int:
    run_path = Path("runs") / args.run_id
    ensure_dir(run_path)
    cfg = BoxConfig.load(_config_path(args.run_id) if _config_path(args.run_id).exists() else None)
    cfg.run_id = args.run_id
    cfg.run_dir = str(run_path)
    if args.model:
        cfg.model_name = args.model
    if args.model_url:
        cfg.model_base_url = args.model_url
    if args.sandbox:
        cfg.sandbox = args.sandbox
    cfg.save(run_path / "config.json")
    vkey, lkey = _keys(cfg)
    print(f"initialized {run_path}")
    print(f"  model: {cfg.model_name} @ {cfg.model_base_url}")
    print(f"  sandbox: {cfg.sandbox}")
    print(f"  verifier key: {cfg.verifier_key_file} ({len(vkey)} bytes)")
    print(f"  ledger key: {cfg.ledger_key_file} ({len(lkey)} bytes)")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    checks: list[tuple[str, bool, str]] = []
    checks.append(("python", sys.version_info >= (3, 10), sys.version.split()[0]))
    bwrap = which("bwrap")
    checks.append(("bwrap", bool(bwrap), bwrap or "not found (guest falls back to unsafe subprocess)"))
    userns = Path("/proc/sys/kernel/unprivileged_userns_clone")
    if userns.exists():
        value = userns.read_text(encoding="utf-8").strip()
        checks.append(("unprivileged_userns", value == "1", value))
    model = ModelClient(cfg.model_base_url, cfg.model_name)
    ok, detail = model.ping()
    checks.append(("model_endpoint", ok, detail))
    vpath = cfg.verifier_socket_path()
    if vpath.exists():
        try:
            key = Path(cfg.verifier_key_file).read_text(encoding="utf-8").strip()
            client = VerifierClient(vpath, bytes.fromhex(key))
            checks.append(("verifier", client.ping(), str(vpath)))
        except Exception as exc:
            checks.append(("verifier", False, f"{type(exc).__name__}: {exc}"))
    else:
        checks.append(("verifier", False, f"not running at {vpath}"))
    try:
        usage = shutil.disk_usage(".")
        checks.append(("disk_free", usage.free > 5 * 1024**3, f"{usage.free / 1024**3:.1f} GiB free"))
    except OSError as exc:
        checks.append(("disk_free", False, str(exc)))
    for name, ok, detail in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name:22} {detail}")
    return 0 if all(ok for _, ok, _ in checks) else 1


def cmd_run(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    cfg.ensure_run()
    vkey, lkey = _keys(cfg)
    ledger = Ledger(cfg.ledger_path(), lkey)
    verifier = _start_verifier(cfg, cfg.verifier_key_file)
    model = ModelClient(
        cfg.model_base_url,
        cfg.model_name,
        temperature=cfg.model_temperature,
        top_p=cfg.model_top_p,
        timeout=cfg.model_timeout,
        retries=cfg.model_retries,
    )
    genotype_path = Path(args.genotype) if args.genotype else cfg.run_path / "latest_genotype.json"
    genotype = load_genotype(genotype_path if genotype_path.exists() else None)
    parent_memories = Path(args.memories) if args.memories else None
    lifetime = Lifetime(
        cfg,
        args.gen,
        genotype,
        parent_memories,
        model,
        ledger,
        verifier,
        holdout=False,
    )
    result = lifetime.run()
    print(json.dumps(result.to_dict(), indent=2))
    print(f"\nledger: {cfg.ledger_path()}")
    print(f"snapshot: {cfg.gen_dir(args.gen) / 'snapshot.tar.gz'}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    if args.time_scale is None:
        cfg.time_scale = 20.0
    cfg.ensure_run()
    vkey, lkey = _keys(cfg)
    ledger = Ledger(cfg.ledger_path(), lkey)
    verifier = _start_verifier(cfg, cfg.verifier_key_file)
    seconds = int(float(args.minutes) * 60)
    result = run_demo(cfg, ledger, verifier, seconds=seconds)
    print(json.dumps(result.to_dict(), indent=2))
    return 0 if result.verified > 0 else 1


def cmd_generations(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    cfg.ensure_run()
    vkey, lkey = _keys(cfg)
    ledger = Ledger(cfg.ledger_path(), lkey)
    verifier = _start_verifier(cfg, cfg.verifier_key_file)
    model = ModelClient(
        cfg.model_base_url,
        cfg.model_name,
        temperature=cfg.model_temperature,
        top_p=cfg.model_top_p,
        timeout=cfg.model_timeout,
        retries=cfg.model_retries,
    )
    genotype = load_genotype(cfg.run_path / "latest_genotype.json")
    memories: str | None = None
    for gen in range(args.start, args.start + args.count):
        summary = run_generation(
            cfg,
            gen,
            genotype,
            memories,
            model,
            ledger,
            verifier,
            do_holdout=cfg.holdout_enabled,
        )
        print(
            json.dumps(
                {
                    "gen": gen,
                    "best_lineage": summary["best_lineage"],
                    "best_score": summary["best_score"],
                    "training_score": summary["best_result"]["training_score"],
                },
                indent=2,
            )
        )
        genotype = summary["best_genotype"]
        memories = summary["best_memories"]
    return 0


def cmd_acceptance(args: argparse.Namespace) -> int:
    checks = run_acceptance()
    for check in checks:
        print(f"{'PASS' if check['pass'] else 'FAIL'}  {check['name']}")
        if not check["pass"]:
            print(json.dumps(check.get("details", {}), indent=2)[:4000])
    failed = [c for c in checks if not c["pass"]]
    print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed")
    return 1 if failed else 0


def cmd_ledger(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    path = Path(args.path) if args.path else cfg.ledger_path()
    key_path = Path(args.key_file) if getattr(args, "key_file", None) else Path(cfg.ledger_key_file)
    entries = read_jsonl(path)
    print(json.dumps(summarize(entries), indent=2))
    if key_path.exists():
        try:
            key = bytes.fromhex(key_path.read_text(encoding="utf-8").strip())
        except ValueError as exc:
            print(f"PROBLEMS:\n  - invalid ledger key file {key_path}: {exc}")
            return 1
        problems = verify_ledger(path, key)
        mode = "hash+HMAC"
    else:
        problems = verify_ledger_hash_chain(path)
        mode = "hash only"
        print(
            f"WARNING: ledger key not found at {key_path}; "
            "hash chain checked, HMAC signatures NOT verified"
        )
    if problems:
        print("PROBLEMS:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print(f"ledger OK ({mode}): {path} ({len(entries)} entries)")
    return 0


def cmd_tasks(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    path = cfg.gen_dir(args.gen) / "tasks_index.json"
    data = read_json(path)
    if not data:
        print(f"no task index at {path}; run the generation first")
        return 1
    print(json.dumps(data, indent=2))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    gens = sorted(cfg.run_path.glob("generation_*.json"))
    print(f"run: {cfg.run_path}")
    print(f"ledger: {cfg.ledger_path()} ({len(read_jsonl(cfg.ledger_path()))} entries)")
    for path in gens:
        data = read_json(path, {}) or {}
        print(
            f"  gen {data.get('gen'):>3}: score={data.get('best_score')} "
            f"lineage={data.get('best_lineage')} "
            f"verified={data.get('best_result', {}).get('verified')} "
            f"transfer={data.get('best_transfer', 0.0)}"
        )
    return 0


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="box", description="THE BOX experiment harness")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init", help="create a run directory and keys")
    p.add_argument("--run-id", default="dev")
    p.add_argument("--model", default=None)
    p.add_argument("--model-url", default=None)
    p.add_argument("--sandbox", default=None, choices=["bwrap", "subprocess"])
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("doctor", help="check the host, model, and verifier")
    p.add_argument("--run-id", default="dev")
    p.add_argument("--config", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--model-url", default=None)
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("run", help="run one lifetime")
    p.add_argument("--run-id", default="dev")
    p.add_argument("--config", default=None)
    p.add_argument("--gen", type=int, default=0)
    p.add_argument("--minutes", type=float, default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--model-url", default=None)
    p.add_argument("--sandbox", default=None, choices=["bwrap", "subprocess"])
    p.add_argument("--time-scale", type=float, default=None)
    p.add_argument("--genotype", default=None)
    p.add_argument("--memories", default=None)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("demo", help="scripted plumbing demo (not a model run)")
    p.add_argument("--run-id", default="demo")
    p.add_argument("--config", default=None)
    p.add_argument("--minutes", type=float, default=3)
    p.add_argument("--model", default=None)
    p.add_argument("--model-url", default=None)
    p.add_argument("--sandbox", default=None, choices=["bwrap", "subprocess"])
    p.add_argument("--time-scale", type=float, default=None)
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("generations", help="run a sequence of generations")
    p.add_argument("--run-id", default="dev")
    p.add_argument("--config", default=None)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--minutes", type=float, default=10)
    p.add_argument("--model", default=None)
    p.add_argument("--model-url", default=None)
    p.add_argument("--sandbox", default=None, choices=["bwrap", "subprocess"])
    p.add_argument("--population", type=int, default=None)
    p.add_argument("--holdout", action="store_true", default=None)
    p.set_defaults(func=cmd_generations)

    p = sub.add_parser("acceptance", help="run stage acceptance checks")
    p.set_defaults(func=cmd_acceptance)

    p = sub.add_parser("ledger", help="verify the ledger")
    p.add_argument("--run-id", default="dev")
    p.add_argument("--config", default=None)
    p.add_argument("--path", default=None)
    p.add_argument("--key-file", default=None)
    p.set_defaults(func=cmd_ledger)

    p = sub.add_parser("tasks", help="show the task index")
    p.add_argument("--run-id", default="dev")
    p.add_argument("--config", default=None)
    p.add_argument("--gen", type=int, default=0)
    p.set_defaults(func=cmd_tasks)

    p = sub.add_parser("status", help="show generation scores")
    p.add_argument("--run-id", default="dev")
    p.add_argument("--config", default=None)
    p.set_defaults(func=cmd_status)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        if os.environ.get("BOX_DEBUG"):
            raise
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
