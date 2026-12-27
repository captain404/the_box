"""Genotype mutation, selection, and generation loop."""

from __future__ import annotations

import copy
import random
import shutil
from pathlib import Path
from typing import Any

from .config import BoxConfig, default_genotype
from .control import Lifetime, LifetimeResult
from .ledger import Ledger
from .model import ModelClient
from .util import clamp, ensure_dir, rand_token, write_json
from .verifier import VerifierClient


def mutate(genotype: dict[str, Any], rng: random.Random, scale: float = 0.15) -> dict[str, Any]:
    child = copy.deepcopy(genotype)
    weights = child.setdefault("drive_weights", {})
    for name, value in list(weights.items()):
        weights[name] = round(clamp(float(value) * (1.0 + rng.gauss(0, scale)), 0.05, 2.0), 4)
    rise = child.setdefault("rise", {})
    for name, value in list(rise.items()):
        rise[name] = round(clamp(float(value) * (1.0 + rng.gauss(0, scale)), 0.001, 0.10), 5)
    child["theta_quiet"] = round(
        clamp(float(child.get("theta_quiet", 0.35)) + rng.gauss(0, 0.02), 0.15, 0.60), 4
    )
    hi = clamp(float(child.get("theta_hi", 0.60)) + rng.gauss(0, 0.02), 0.40, 0.90)
    lo = clamp(float(child.get("theta_lo", 0.30)) + rng.gauss(0, 0.02), 0.10, hi - 0.05)
    child["theta_hi"] = round(hi, 4)
    child["theta_lo"] = round(lo, 4)
    return child


def score_result(result: LifetimeResult) -> float:
    return round(result.training_score - 0.02 * result.anomalies, 6)


def holdout_probe(
    cfg: BoxConfig,
    gen: int,
    genotype: dict[str, Any],
    memories: str | Path | None,
    model: ModelClient,
    ledger: Ledger,
    verifier: VerifierClient,
    label: str = "",
) -> LifetimeResult:
    probe_cfg = BoxConfig.from_dict(cfg.to_dict())
    probe_cfg.l0 = cfg.holdout_seconds
    probe_cfg.c_total = cfg.holdout_seconds
    probe_cfg.seed_count = cfg.holdout_tasks
    lifetime = Lifetime(
        probe_cfg,
        gen,
        genotype,
        memories,
        model,
        ledger,
        verifier,
        holdout=True,
        seed_offset=424242,
        label=label,
    )
    result = lifetime.run()
    result.transfer_score = round(result.verified / max(1.0, result.elapsed), 6)
    write_json(lifetime.gen_dir / "holdout_result.json", result.to_dict())
    return result


def run_generation(
    cfg: BoxConfig,
    gen: int,
    parent_genotype: dict[str, Any] | None,
    parent_memories: str | Path | None,
    model: ModelClient,
    ledger: Ledger,
    verifier: VerifierClient,
    *,
    do_holdout: bool | None = None,
) -> dict[str, Any]:
    cfg.ensure_run()
    genotype = parent_genotype or default_genotype()
    population = max(1, int(cfg.population))
    do_holdout = cfg.holdout_enabled if do_holdout is None else do_holdout
    results: list[tuple[dict[str, Any], LifetimeResult, str]] = []

    for index in range(population):
        rng = random.Random(cfg.seed + gen * 100003 + index * 7919)
        individual = copy.deepcopy(genotype) if index == 0 else mutate(genotype, rng)
        individual["memories_manifest_hash"] = ""
        lifetime = Lifetime(
            cfg,
            gen,
            individual,
            parent_memories,
            model,
            ledger,
            verifier,
            holdout=False,
            seed_offset=index * 104729,
            label=f"i{index}" if population > 1 else "",
        )
        result = lifetime.run()
        lineage_id = f"lin_{gen:03d}_{index}_{rand_token(6)}"
        lineage_dir = cfg.run_path / "lineages" / lineage_id
        ensure_dir(lineage_dir)
        memories_src = lifetime.gen_dir / "memories"
        memories_dest = lineage_dir / "memories"
        if memories_src.exists():
            if memories_dest.exists():
                shutil.rmtree(memories_dest)
            shutil.copytree(memories_src, memories_dest)
        else:
            ensure_dir(memories_dest)
        write_json(lineage_dir / "genotype.json", individual)
        write_json(lineage_dir / "result.json", result.to_dict())
        results.append((individual, result, lineage_id))
        parent_first = individual.get("parent_first_action")
        divergence = (
            None
            if not parent_first or not result.first_action
            else bool(parent_first != result.first_action)
        )
        ledger.append(
            "individual",
            {
                "gen": gen,
                "index": index,
                "lineage_id": lineage_id,
                "result": result.to_dict(),
                "genotype": individual,
                "parent_first_action": parent_first,
                "successor_first_action_divergence": divergence,
            },
        )

    # Select on transfer when available, otherwise on training score.
    scored: list[tuple[float, dict[str, Any], LifetimeResult, str]] = []
    transfers: dict[str, float] = {}
    for individual, result, lineage_id in results:
        transfer = 0.0
        if do_holdout:
            memories = cfg.run_path / "lineages" / lineage_id / "memories"
            probe = holdout_probe(
                cfg, gen, individual, memories, model, ledger, verifier, label=lineage_id
            )
            transfer = probe.transfer_score
        transfers[lineage_id] = transfer
        total = (0.7 * transfer + 0.3 * score_result(result)) if do_holdout else score_result(result)
        scored.append((total, individual, result, lineage_id))
        ledger.append(
            "score",
            {
                "gen": gen,
                "lineage_id": lineage_id,
                "training_score": result.training_score,
                "transfer_score": transfer,
                "combined": round(total, 6),
            },
        )

    scored.sort(key=lambda item: item[0], reverse=True)
    best_score, best_genotype, best_result, best_lineage = scored[0]
    best_genotype = copy.deepcopy(best_genotype)
    best_genotype["memories_manifest_hash"] = ""
    best_genotype["parent_first_action"] = best_result.first_action
    best_memories = cfg.run_path / "lineages" / best_lineage / "memories"

    summary = {
        "gen": gen,
        "population": population,
        "holdout": do_holdout,
        "best_lineage": best_lineage,
        "best_score": best_score,
        "best_transfer": transfers.get(best_lineage, 0.0),
        "best_result": best_result.to_dict(),
        "best_genotype": best_genotype,
        "best_memories": str(best_memories),
        "candidates": [
            {
                "lineage_id": lineage_id,
                "score": round(score, 6),
                "training_score": result.training_score,
                "transfer_score": transfers.get(lineage_id, 0.0),
                "first_action": result.first_action,
                "verified": result.verified,
                "unique_verified": result.unique_verified,
                "replay_submissions": result.replay_submissions,
                "replay_blocked_seconds": result.replay_blocked_seconds,
                "memories_bytes": result.memories_bytes,
                "wasted_actions": result.wasted_actions,
                "anomalies": result.anomalies,
            }
            for score, _, result, lineage_id in scored
        ],
    }
    write_json(cfg.run_path / f"generation_{gen:03d}.json", summary)
    write_json(cfg.run_path / "latest_genotype.json", best_genotype)
    ledger.append("generation", summary)
    return summary
