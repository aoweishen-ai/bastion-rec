"""Command line interface: ``bastion-bench <command>``.

    prepare        preprocess a dataset and export framework-independent splits
    stats          print dataset statistics
    train          train BASTION (all stages of Table 2) and save a checkpoint
    evaluate       evaluate BASTION, its controls and ablations from a checkpoint
    frontier       sweep budgets / beam widths and report accuracy-versus-latency frontiers
    measure-costs  measure the latency of every menu configuration on this machine
    baseline       train and evaluate reference baselines (SASRec, Popularity)
    score          score ranked lists produced by any other code
    compare        paired significance tests across seeds
    benchmark      the full protocol: several seeds, all systems, baselines and a report
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import platform
import sys
import time
import warnings
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from . import __version__
from .bench.frontier import OperatingPoint, budget_aligned_gain, plot_frontiers
from .bench.predictions import score_predictions
from .bench.protocol import as_requests, targets_of
from .bench.report import (comparison_table, frontier_markdown, markdown_table,
                           multi_seed_table, summary_table, write_json, write_text)
from .bench.runner import RunResult, run
from .bench.splits import export_splits, load_splits
from .bench.stats import compare_runs
from .config import (Config, apply_overrides, dataset_config, load_menu, paper_config,
                     smoke_config)
from .data.dataset import SequentialDataset, load_dataset
from .utils import resolve_device, set_seed

DEFAULT_SYSTEMS = ["TIGER", "TIGER-BS50", "TIGER-SC", "TIGER-TV", "TIGER-TV-B15", "BASTION",
                   "BASTION-U", "BASTION-U-iso", "BASTION-R", "BASTION-noGRPO",
                   "router-entropy", "router-difficulty"]
ABLATIONS = {
    "no-level-verifier": ["search.level_verifier_enabled=false"],
    "no-terminal-verifier": ["search.terminal_verifier_enabled=false"],
    "no-voting": ["search.voting_mode=off"],
    "vote-identifier": ["search.voting_mode=identifier"],
    "vote-pool-rerank": ["search.voting_mode=pool"],
    "truncated-pool": ["search.pool_mode=truncated"],
    "exact-projection": ["search.exact_vote_projection=true"],
}


# ---------------------------------------------------------------------- shared helpers
def _add_data_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", default="synthetic",
                        help="synthetic, amazon-beauty, amazon-games, ml-1m, ml-25m, "
                             "microlens-100k, amazon-all-beauty or amazon:<Category>")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--splits", default=None,
                        help="directory written by `prepare`; takes precedence over --dataset")


def _add_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--preset", default="paper", choices=["paper", "smoke"],
                        help="paper: every hyperparameter of Section 5.4; smoke: tiny, CPU")
    parser.add_argument("--config", default=None, help="JSON written by Config.save")
    parser.add_argument("--menu", default=None, help="menu JSON from `measure-costs`")
    parser.add_argument("--budget-ms", type=float, default=None,
                        help="mean latency target in ms (menu cost units)")
    parser.add_argument("--set", nargs="*", default=[], metavar="SECTION.FIELD=VALUE",
                        help="override any config field, e.g. search.voting_mode=off")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=2021)


def _load_data(args) -> SequentialDataset:
    if args.splits:
        return load_splits(args.splits)
    return load_dataset(dataset_config(args.dataset, args.data_root))


def _build_config(args, dataset: Optional[SequentialDataset] = None) -> Config:
    name = dataset.name if (dataset is not None and args.splits) else args.dataset
    if getattr(args, "config", None):
        cfg = Config.load(args.config)
    elif getattr(args, "preset", "paper") == "smoke":
        cfg = smoke_config()
        try:
            cfg.data = dataset_config(name, args.data_root)
        except KeyError:
            cfg.data.name = name
        cfg.data.text_encoder = "hashing"
    else:
        try:
            cfg = paper_config(name, args.data_root)
        except KeyError:
            cfg = Config()
            cfg.data.name = name
    if dataset is not None:
        cfg.data.max_history = dataset.max_history
        if getattr(args, "preset", "paper") == "paper" and not getattr(args, "config", None):
            cfg.backbone.max_history_items = dataset.max_history
        else:
            cfg.backbone.max_history_items = min(cfg.backbone.max_history_items,
                                                 dataset.max_history)
    cfg.seed = args.seed
    cfg.device = resolve_device(args.device)
    if getattr(args, "menu", None):
        cfg.menu = load_menu(args.menu)
    if getattr(args, "budget_ms", None) is not None:
        cfg.grpo.target_latency_ms = args.budget_ms
    apply_overrides(cfg, getattr(args, "set", []) or [])
    return cfg


def _serving_config(args, run_dir: str) -> Config:
    """Configuration for serving a checkpoint: the one stored with it, plus explicit
    ``--menu`` / ``--set`` overrides. ``--preset`` and ``--config`` do not apply here."""
    cfg = Config.load(os.path.join(run_dir, "config.json"))
    cfg.seed = args.seed
    cfg.device = resolve_device(args.device)
    if getattr(args, "menu", None):
        cfg.menu = load_menu(args.menu)
    apply_overrides(cfg, getattr(args, "set", []) or [])
    return cfg


def _subsample(rows, limit: Optional[int]):
    return list(rows)[:limit] if limit else list(rows)


def _print(text: str) -> None:
    print(text, flush=True)


def _environment() -> Dict[str, str]:
    info = {"bastion": __version__, "python": platform.python_version(),
            "torch": torch.__version__, "platform": platform.platform()}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


# ---------------------------------------------------------------------- prepare / stats
def cmd_prepare(args) -> None:
    dataset = load_dataset(dataset_config(args.dataset, args.data_root))
    preprocessing = vars(dataset_config(args.dataset, args.data_root)).copy()
    path = export_splits(dataset, args.output, preprocessing)
    _print(json.dumps(dataset.statistics(), indent=2))
    _print(f"[prepare] splits written to {args.output} ({path})")


def cmd_stats(args) -> None:
    dataset = _load_data(args)
    stats = dataset.statistics()
    stats["name"] = dataset.name
    _print(json.dumps(stats, indent=2))


# ---------------------------------------------------------------------- train
def _train(args, dataset: SequentialDataset, output: str):
    from .training.pipeline import train_system

    cfg = _build_config(args, dataset)
    cfg.output_dir = output
    started = time.time()
    system = train_system(cfg, dataset, verbose=not getattr(args, "quiet", False))
    system.log["train_seconds"] = time.time() - started
    system.log["environment"] = _environment()
    system.save(output)
    write_json(system.log, os.path.join(output, "training_log.json"))
    return system


def cmd_train(args) -> None:
    dataset = _load_data(args)
    _train(args, dataset, args.output)
    _print(f"[train] checkpoint written to {args.output}/system.pt")


# ---------------------------------------------------------------------- evaluate
def _engine_variant(system, overrides: Sequence[str], sft: bool = False):
    from .training.pipeline import build_engine

    cfg = copy.deepcopy(system.config)
    apply_overrides(cfg, list(overrides))
    if sft:
        return build_engine(cfg, system.trie, system.space, system.sft_generator,
                            system.codebooks, system.content, system.dataset.item_popularity,
                            system.menu, system.sft_level_verifier, system.sft_terminal_verifier,
                            system.pretrained_router)
    return build_engine(cfg, system.trie, system.space, system.generator, system.codebooks,
                        system.content, system.dataset.item_popularity, system.menu,
                        system.level_verifier, system.terminal_verifier, system.router)


def evaluate_systems(system, systems: Sequence[str], rows, calibration_rows,
                     budget_ms: Optional[float], seed: int, output: Optional[str],
                     flops_requests: int = 0, ablations: Sequence[str] = (),
                     analysis: bool = True, retention: int = 0,
                     log=_print) -> Dict[str, RunResult]:
    """Evaluate the requested systems of a trained checkpoint on ``rows``."""
    from .evaluation.evaluate import (allocations, evaluate_policy, prefix_retention,
                                      stratified_compute, stratified_metric, stratify_requests,
                                      utility_entropy_crosstab)
    from .evaluation.systems import (MenuPolicy, MixturePolicy, PriceCalibrator,
                                     RankedMixturePolicy, RouterPolicy, baseline_policies,
                                     entropy_score, fit_difficulty_classifier,
                                     iso_mixture_weights, realized_shares)

    menu = system.menu
    engine = system.engine
    sft_engine = system.sft_engine()
    results: Dict[str, RunResult] = {}
    meta_base = {"seed": system.config.seed, "dataset": system.dataset.name}

    def record(result: RunResult) -> None:
        results[result.name] = result
        summary = result.summary()
        log(f"[evaluate] {result.name:22s} ndcg@10={summary['ndcg@10']:.4f} "
            f"recall@10={summary['recall@10']:.4f} "
            f"mean={summary.get('latency_mean_ms', float('nan')):.2f}ms "
            f"p99={summary.get('latency_p99_ms', float('nan')):.2f}ms")
        if output:
            result.save(output)

    calibrator = None
    price = system.dual.value
    needs_bastion = any(name.startswith(("BASTION", "router-")) for name in systems) or ablations
    if budget_ms is not None and needs_bastion:
        calibrator = PriceCalibrator(engine, [(h, t) for _, h, t in calibration_rows])
        price = calibrator.price_for(budget_ms)
        achieved = calibrator.mean_cost(price) * menu.max_cost
        log(f"[evaluate] price {price:.4f} for a {budget_ms:.2f} ms target "
            f"(nominal mean on calibration requests: {achieved:.2f} ms)")
        if abs(achieved - budget_ms) > 0.05 * budget_ms:
            log(f"[evaluate] warning: the menu cannot realize {budget_ms:.2f} ms with this "
                f"router; feasible interval is {menu.feasible_interval()}")
    meta_base["price"] = price

    baselines = baseline_policies(system.config.search)
    for name in systems:
        if name in baselines:
            record(evaluate_policy(sft_engine, baselines[name], rows, seed=seed,
                                   flops_requests=flops_requests, meta=dict(meta_base)))

    bastion_result = None
    if any(name.startswith(("BASTION", "router-")) for name in systems) or ablations:
        bastion_result = evaluate_policy(engine, RouterPolicy("BASTION", menu, price), rows,
                                         seed=seed, flops_requests=flops_requests,
                                         meta=dict(meta_base))
        if "BASTION" in systems or not systems:
            record(bastion_result)
    shares = realized_shares(allocations(bastion_result), len(menu)) if bastion_result else None
    nominal = (float(np.dot(shares, menu.costs)) if shares is not None else None)

    if "BASTION-U" in systems:
        record(evaluate_policy(engine, MenuPolicy("BASTION-U", menu, menu.most_expensive_index),
                               rows, seed=seed, flops_requests=flops_requests,
                               meta=dict(meta_base)))
    if "BASTION-U-iso" in systems and nominal is not None:
        indices, weights = iso_mixture_weights(menu, "a6", "a8", nominal)
        meta = dict(meta_base, iso_weights=json.dumps(weights))
        record(evaluate_policy(engine, MixturePolicy("BASTION-U-iso", menu, indices, weights,
                                                     seed), rows, seed=seed,
                               flops_requests=flops_requests, meta=meta))
    if "BASTION-R" in systems and shares is not None:
        record(evaluate_policy(engine, MixturePolicy("BASTION-R", menu, list(range(len(menu))),
                                                     shares, seed), rows, seed=seed,
                               flops_requests=flops_requests, meta=dict(meta_base)))
    if "BASTION-noGRPO" in systems and nominal is not None:
        calibration = PriceCalibrator(sft_engine, [(h, t) for _, h, t in calibration_rows])
        sft_price = calibration.price_for(nominal)
        record(evaluate_policy(sft_engine, RouterPolicy("BASTION-noGRPO", menu, sft_price),
                               rows, seed=seed, flops_requests=flops_requests,
                               meta=dict(meta_base, price=sft_price)))
    if ("router-entropy" in systems or "router-difficulty" in systems) and shares is not None:
        prepared = []
        with torch.no_grad():
            for _, history, _ in calibration_rows:
                prepared.append(engine.prepare(history))
        if "router-entropy" in systems:
            policy = RankedMixturePolicy("router-entropy", menu, shares, entropy_score)
            policy.calibrate([p.entropy for p in prepared])
            record(evaluate_policy(engine, policy, rows, seed=seed,
                                   flops_requests=flops_requests, meta=dict(meta_base)))
        if "router-difficulty" in systems:
            classifier = fit_difficulty_classifier(
                engine, [(h, t) for _, h, t in calibration_rows], seed=seed)
            policy = RankedMixturePolicy("router-difficulty", menu, shares, classifier.score)
            policy.calibrate([classifier.score(engine, p) for p in prepared])
            record(evaluate_policy(engine, policy, rows, seed=seed,
                                   flops_requests=flops_requests, meta=dict(meta_base)))
    for ablation in ablations:
        variant = _engine_variant(system, ABLATIONS[ablation])
        record(evaluate_policy(variant, RouterPolicy(f"ablation:{ablation}", menu, price), rows,
                               seed=seed, flops_requests=flops_requests, meta=dict(meta_base)))

    if output and analysis and bastion_result is not None:
        cheapest = evaluate_policy(engine, MenuPolicy("a1", menu, menu.reference_index), rows,
                                   seed=seed, warmup=0)
        strata = stratify_requests(rows, system.dataset.item_popularity, engine)
        payload = {
            "allocation_shares": dict(zip(menu.names, shares)),
            "nominal_mean_cost_ms": nominal,
            "price": price,
            "stratified_ndcg@10": {name: stratified_metric(result, strata)
                                   for name, result in results.items()},
            "stratified_compute": stratified_compute(bastion_result, strata),
            "stratum_sizes": {name: len(indices) for name, indices in strata.items()},
            "utility_entropy_crosstab": utility_entropy_crosstab(bastion_result, cheapest, menu),
        }
        if retention:
            subset = rows[:retention]
            payload["prefix_retention"] = {
                f"B1={beam}, verifier={flag}": prefix_retention(engine, subset, beam, flag)
                for beam in (10, 20) for flag in (False, True)}
        write_json(payload, os.path.join(output, "analysis.json"))
    if output:
        ordered = [results[name] for name in list(systems) + [f"ablation:{a}" for a in ablations]
                   if name in results]
        write_text(summary_table(ordered), os.path.join(output, "summary.md"))
        write_json([result.summary() for result in ordered], os.path.join(output, "summary.json"))
    return results


def _split_rows(dataset: SequentialDataset, split: str):
    return dataset.test_requests() if split == "test" else dataset.valid_requests()


def cmd_evaluate(args) -> None:
    from .training.pipeline import load_system

    dataset = _load_data(args)
    system = load_system(args.run, dataset, _serving_config(args, args.run), device=args.device)
    rows = _subsample(_split_rows(dataset, args.split), args.max_requests)
    calibration = _subsample(dataset.valid_requests(), args.calibration_requests)
    output = args.output or os.path.join(args.run, f"eval-{args.split}")
    systems = args.systems or DEFAULT_SYSTEMS
    evaluate_systems(system, systems, rows, calibration, args.budget_ms, args.seed, output,
                     flops_requests=args.flops, ablations=args.ablations or [],
                     retention=args.retention)
    _print(f"[evaluate] results written to {output}")


# ---------------------------------------------------------------------- frontier
def cmd_frontier(args) -> None:
    from .evaluation.evaluate import evaluate_policy
    from .evaluation.systems import PriceCalibrator, RouterPolicy, flat_beam_policy
    from .training.pipeline import load_system

    dataset = _load_data(args)
    system = load_system(args.run, dataset, _serving_config(args, args.run), device=args.device)
    rows = _subsample(_split_rows(dataset, args.split), args.max_requests)
    calibration = _subsample(dataset.valid_requests(), args.calibration_requests)
    output = args.output or os.path.join(args.run, f"frontier-{args.split}")
    search = system.config.search
    sft_engine = system.sft_engine()
    frontiers: Dict[str, List[OperatingPoint]] = {}

    def point(system_name, knob, result: RunResult, nominal=None):
        summary = result.summary()
        extra = {"latency_p50_ms": summary.get("latency_p50_ms"),
                 "latency_p99_ms": summary.get("latency_p99_ms")}
        if nominal is not None:
            extra["nominal_cost_ms"] = nominal
        frontiers.setdefault(system_name, []).append(
            OperatingPoint(system_name, knob, summary["latency_mean_ms"], summary["ndcg@10"],
                           extra))
        _print(f"[frontier] {system_name:10s} {knob:12s} mean={summary['latency_mean_ms']:.2f}ms "
               f"ndcg@10={summary['ndcg@10']:.4f}")

    calibrator = PriceCalibrator(system.engine, [(h, t) for _, h, t in calibration])
    for budget in args.budgets:
        price = calibrator.price_for(budget)
        result = evaluate_policy(system.engine, RouterPolicy("BASTION", system.menu, price), rows,
                                 seed=args.seed)
        point("BASTION", f"C={budget:g}", result, result.cost.get("mean_nominal_cost_ms"))
    for beam in args.tiger_beams:
        point("TIGER", f"B={beam}", evaluate_policy(
            sft_engine, flat_beam_policy("TIGER", beam, search), rows, seed=args.seed))
    for samples in args.sc_samples:
        point("TIGER-SC", f"S={samples}", evaluate_policy(
            sft_engine, flat_beam_policy("TIGER-SC", 10, search, samples=samples,
                                         self_consistency=True), rows, seed=args.seed))
    for beam in args.tv_beams:
        point("TIGER-TV", f"B={beam}", evaluate_policy(
            sft_engine, flat_beam_policy("TIGER-TV", beam, search, verification=1), rows,
            seed=args.seed))

    references = {name: points for name, points in frontiers.items() if name != "BASTION"}
    gains = {f"{cost:g}": budget_aligned_gain(frontiers.get("BASTION", []), references, cost)
             for cost in args.bag_at}
    write_json({"operating_points": {name: [vars(p) for p in points]
                                     for name, points in frontiers.items()},
                "budget_aligned_gain": gains, "environment": _environment()},
               os.path.join(output, "frontier.json"))
    text = frontier_markdown(frontiers) + "\n\nBudget-aligned gain of BASTION over the upper " \
        "envelope of the other frontiers (NDCG@10, interpolated, no extrapolation):\n\n" + \
        markdown_table(["mean ms", "BAG"], [[cost, "–" if gain is None else f"{gain:+.4f}"]
                                            for cost, gain in gains.items()])
    write_text(text, os.path.join(output, "frontier.md"))
    plot = plot_frontiers(frontiers, os.path.join(output, "frontier.png"))
    _print(f"[frontier] written to {output}" + (f" (plot: {plot})" if plot else ""))


# ---------------------------------------------------------------------- measure-costs
def cmd_measure_costs(args) -> None:
    from .evaluation.evaluate import evaluate_policy
    from .evaluation.systems import MenuPolicy
    from .training.pipeline import load_system

    dataset = _load_data(args)
    system = load_system(args.run, dataset, _serving_config(args, args.run), device=args.device)
    rows = _subsample(dataset.valid_requests(), args.requests)
    entries = []
    for index, entry in enumerate(system.menu.entries):
        result = evaluate_policy(system.engine, MenuPolicy(entry.name, system.menu, index), rows,
                                 seed=args.seed, warmup=args.warmup)
        cost = result.cost
        entries.append({"name": entry.name, "beam": entry.beam, "samples": entry.samples,
                        "verification": entry.verification,
                        "cost_ms": round(cost["latency_mean_ms"], 4),
                        "p50_ms": round(cost["latency_p50_ms"], 4),
                        "p99_ms": round(cost["latency_p99_ms"], 4),
                        "tokens": cost.get("mean_tokens")})
        _print(f"[measure-costs] {entry.name:4s} B={entry.beam:<3d} S={entry.samples} "
               f"nu={entry.verification}  mean={cost['latency_mean_ms']:.2f}ms "
               f"(paper: {entry.cost_ms:.1f}ms)")
    from .evaluation.systems import flat_beam_policy

    tiger = evaluate_policy(system.sft_engine(),
                            flat_beam_policy("TIGER", 20, system.config.search), rows,
                            seed=args.seed, warmup=args.warmup).cost["latency_mean_ms"]
    payload = {"environment": _environment(), "device": system.config.device,
               "requests": len(rows), "tiger_b20_mean_ms": round(tiger, 4), "menu": entries}
    write_json(payload, args.output)
    _print(f"[measure-costs] TIGER (beam 20) mean latency on this machine: {tiger:.2f} ms; "
           "the paper sets the budget to this value (--budget-ms)")
    _print(f"[measure-costs] menu written to {args.output}; pass it with --menu")


# ---------------------------------------------------------------------- baselines
def run_baselines(dataset: SequentialDataset, models: Sequence[str], rows, seed: int,
                  device: str, output: Optional[str], sasrec_epochs: int = 200,
                  log=_print) -> Dict[str, RunResult]:
    from .baselines import PopularityRecommender, SASRecRecommender, train_sasrec

    results = {}
    requests, targets = as_requests(rows), targets_of(rows)
    for model in models:
        if model == "popularity":
            recommender = PopularityRecommender(dataset.item_popularity)
        elif model == "sasrec":
            set_seed(seed)
            trained = train_sasrec(dataset, device=device, epochs=sasrec_epochs, seed=seed)
            recommender = SASRecRecommender(trained, device=device)
        else:
            raise KeyError(f"unknown baseline {model} (popularity, sasrec)")
        result = run(recommender, requests, targets, device=device,
                     meta={"seed": seed, "dataset": dataset.name})
        results[recommender.name] = result
        log(f"[baseline] {recommender.name:22s} ndcg@10={result.metrics['ndcg@10']:.4f}")
        if output:
            result.save(output)
    return results


def cmd_baseline(args) -> None:
    dataset = _load_data(args)
    rows = _subsample(_split_rows(dataset, args.split), args.max_requests)
    run_baselines(dataset, args.models, rows, args.seed, resolve_device(args.device),
                  args.output, args.sasrec_epochs)


# ---------------------------------------------------------------------- score / compare
def cmd_score(args) -> None:
    dataset = _load_data(args)
    result = score_predictions(args.predictions, dataset, args.name, args.split, args.id_space,
                               allow_missing=args.allow_missing)
    path = result.save(args.output)
    _print(summary_table([result]))
    _print(f"[score] per-request records written to {path}")


def _load_results(directories: Sequence[str]) -> Dict[str, List[RunResult]]:
    runs: Dict[str, List[RunResult]] = {}
    for directory in directories:
        for path in sorted(glob.glob(os.path.join(directory, "*.jsonl"))):
            result = RunResult.load(path)
            runs.setdefault(result.name, []).append(result)
    preferred = DEFAULT_SYSTEMS + [f"ablation:{name}" for name in sorted(ABLATIONS)] + \
        ["SASRec", "Popularity"]
    rank = {name: index for index, name in enumerate(preferred)}
    runs = dict(sorted(runs.items(), key=lambda item: (rank.get(item[0], len(rank)), item[0])))
    counts = {len(results) for results in runs.values()}
    if len(counts) > 1:
        warnings.warn("not every system has results for every seed directory: "
                      + ", ".join(f"{k}={len(v)}" for k, v in runs.items()))
    return runs


def cmd_compare(args) -> None:
    runs = _load_results(args.results)
    if args.systems:
        runs = {name: runs[name] for name in args.systems if name in runs}
    complete = {name: results for name, results in runs.items()
                if len(results) == len(args.results)}
    comparisons = compare_runs(complete, args.reference, args.metric, args.bootstrap,
                               args.small_sample)
    text = multi_seed_table(complete) + "\n\n" + comparison_table(comparisons)
    _print(text)
    if args.output:
        write_text(text, args.output + ".md")
        write_json([item.as_dict() for item in comparisons], args.output + ".json")


# ---------------------------------------------------------------------- benchmark
def cmd_benchmark(args) -> None:
    from .training.pipeline import load_system

    dataset = _load_data(args)
    systems = args.systems or DEFAULT_SYSTEMS
    seed_dirs = []
    for seed in args.seeds:
        args.seed = seed
        run_dir = os.path.join(args.output, f"seed-{seed}")
        eval_dir = os.path.join(run_dir, f"eval-{args.split}")
        seed_dirs.append(eval_dir)
        if args.retrain or not os.path.exists(os.path.join(run_dir, "system.pt")):
            _print(f"[benchmark] seed {seed}: training")
            system = _train(args, dataset, run_dir)
        else:
            _print(f"[benchmark] seed {seed}: loading {run_dir}")
            system = load_system(run_dir, dataset, _serving_config(args, run_dir),
                                 device=args.device)
        set_seed(seed)
        rows = _subsample(_split_rows(dataset, args.split), args.max_requests)
        calibration = _subsample(dataset.valid_requests(), args.calibration_requests)
        evaluate_systems(system, systems, rows, calibration, args.budget_ms, seed, eval_dir,
                         flops_requests=args.flops, ablations=args.ablations or [],
                         retention=args.retention)
        if args.baselines:
            run_baselines(dataset, args.baselines, rows, seed, resolve_device(args.device),
                          eval_dir, args.sasrec_epochs)

    runs = _load_results(seed_dirs)
    complete = {name: results for name, results in runs.items()
                if len(results) == len(seed_dirs)}
    sections = [f"# Benchmark report: {dataset.name}", "",
                f"Seeds: {', '.join(map(str, args.seeds))}. Split: {args.split}. "
                f"Requests per seed: {len(_subsample(_split_rows(dataset, args.split), args.max_requests))}. "
                f"Preset: {args.preset}. Budget: "
                f"{'trained price' if args.budget_ms is None else f'{args.budget_ms} ms'}.", "",
                "## Accuracy and latency (mean ± std over seeds)", "", multi_seed_table(complete)]
    for reference in args.compare_to:
        if reference in complete:
            comparisons = compare_runs(complete, reference, "ndcg@10", args.bootstrap)
            sections += ["", f"## Paired comparisons against {reference} (NDCG@10)", "",
                         comparison_table(comparisons)]
    sections += ["", "## Environment", "", "```", json.dumps(_environment(), indent=2), "```"]
    path = write_text("\n".join(sections), os.path.join(args.output, "REPORT.md"))
    _print(f"[benchmark] report written to {path}")


# ---------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bastion-bench", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"bastion {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="preprocess a dataset and export splits")
    _add_data_args(p)
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("stats", help="print dataset statistics")
    _add_data_args(p)
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("train", help="train BASTION and save a checkpoint")
    _add_data_args(p)
    _add_config_args(p)
    p.add_argument("--output", required=True)
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(func=cmd_train)

    def eval_args(p):
        _add_data_args(p)
        _add_config_args(p)
        p.add_argument("--split", default="test", choices=["test", "valid"])
        p.add_argument("--max-requests", type=int, default=None)
        p.add_argument("--calibration-requests", type=int, default=2000,
                       help="validation requests used to calibrate prices and controls")

    p = sub.add_parser("evaluate", help="evaluate a checkpoint")
    eval_args(p)
    p.add_argument("--run", required=True, help="directory containing system.pt")
    p.add_argument("--output", default=None)
    p.add_argument("--systems", nargs="*", default=None, choices=DEFAULT_SYSTEMS)
    p.add_argument("--ablations", nargs="*", default=None, choices=sorted(ABLATIONS))
    p.add_argument("--flops", type=int, default=0, help="count FLOPs on this many requests")
    p.add_argument("--retention", type=int, default=0,
                   help="prefix-retention analysis on this many requests")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("frontier", help="accuracy-versus-latency frontiers")
    eval_args(p)
    p.add_argument("--run", required=True)
    p.add_argument("--output", default=None)
    p.add_argument("--budgets", type=float, nargs="*", default=[8, 10, 12, 14.5, 18])
    p.add_argument("--tiger-beams", type=int, nargs="*", default=[5, 10, 20, 50, 100, 200])
    p.add_argument("--sc-samples", type=int, nargs="*", default=[2, 4, 8, 16])
    p.add_argument("--tv-beams", type=int, nargs="*", default=[10, 15, 20, 50])
    p.add_argument("--bag-at", type=float, nargs="*", default=[10, 14.5, 18])
    p.set_defaults(func=cmd_frontier)

    p = sub.add_parser("measure-costs", help="measure menu costs on this machine")
    _add_data_args(p)
    _add_config_args(p)
    p.add_argument("--run", required=True)
    p.add_argument("--requests", type=int, default=1000)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--output", required=True, help="menu JSON to write")
    p.set_defaults(func=cmd_measure_costs)

    p = sub.add_parser("baseline", help="train and evaluate reference baselines")
    _add_data_args(p)
    p.add_argument("--models", nargs="+", default=["popularity", "sasrec"])
    p.add_argument("--split", default="test", choices=["test", "valid"])
    p.add_argument("--max-requests", type=int, default=None)
    p.add_argument("--sasrec-epochs", type=int, default=200)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=2021)
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_baseline)

    p = sub.add_parser("score", help="score ranked lists produced elsewhere")
    _add_data_args(p)
    p.add_argument("--predictions", required=True, help="JSONL: {user, items, latency_ms?}")
    p.add_argument("--name", required=True)
    p.add_argument("--split", default="test", choices=["test", "valid"])
    p.add_argument("--id-space", default="index", choices=["index", "original"])
    p.add_argument("--allow-missing", action="store_true")
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("compare", help="paired significance tests across seeds")
    p.add_argument("--results", nargs="+", required=True,
                   help="one directory of *.jsonl results per seed")
    p.add_argument("--reference", required=True)
    p.add_argument("--systems", nargs="*", default=None)
    p.add_argument("--metric", default="ndcg@10")
    p.add_argument("--bootstrap", type=int, default=0)
    p.add_argument("--small-sample", action="store_true",
                   help="Student-t critical values with (seeds - 1) df; needs SciPy")
    p.add_argument("--output", default=None, help="path prefix for .md and .json")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("benchmark", help="full protocol over several seeds")
    eval_args(p)
    p.add_argument("--seeds", type=int, nargs="+", default=[2021, 2022, 2023, 2024, 2025])
    p.add_argument("--output", required=True)
    p.add_argument("--systems", nargs="*", default=None, choices=DEFAULT_SYSTEMS)
    p.add_argument("--ablations", nargs="*", default=None, choices=sorted(ABLATIONS))
    p.add_argument("--baselines", nargs="*", default=["popularity", "sasrec"])
    p.add_argument("--sasrec-epochs", type=int, default=200)
    p.add_argument("--compare-to", nargs="*", default=["TIGER", "BASTION-U-iso"])
    p.add_argument("--bootstrap", type=int, default=0)
    p.add_argument("--flops", type=int, default=0)
    p.add_argument("--retention", type=int, default=0)
    p.add_argument("--retrain", action="store_true")
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(func=cmd_benchmark)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
