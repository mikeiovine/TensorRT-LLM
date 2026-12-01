# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``trtllm-bench sweep``: measure many points while loading each engine once.

A sweep file lists engines. Each engine is loaded once and then measured at
every listed concurrency and, with speculative decoding, at every listed draft
length::

    dataset: dataset.jsonl
    duration: 120
    engines:
      - id: mtp
        config: mtp.yaml
        concurrency: [1, 8, 32]
        draft_len: [1, 2, 3]
      - id: no_spec
        config: base.yaml
        concurrency: [1, 8, 32]

An engine is built for its largest concurrency and draft length, so smaller
points run with that engine's memory layout rather than one of their own.
"""

import asyncio
import gc
import json
import os
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Optional

import click
from huggingface_hub import snapshot_download
from pydantic import ValidationError
from transformers import PreTrainedTokenizer

from tensorrt_llm import LLM
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.graphs import EXTRA_DRAFT_LENS_ENV
from tensorrt_llm.bench.benchmark import get_general_cli_options, get_llm
from tensorrt_llm.bench.benchmark.utils.asynchronous import async_benchmark
from tensorrt_llm.bench.benchmark.utils.general import generate_warmup_dataset, get_settings
from tensorrt_llm.bench.dataclasses.configuration import RuntimeConfig
from tensorrt_llm.bench.dataclasses.general import (
    BenchmarkEnvironment,
    DatasetMetadata,
    InferenceRequest,
)
from tensorrt_llm.bench.dataclasses.reporting import ReportUtility, StatsKeeper
from tensorrt_llm.bench.dataclasses.sweep import (
    SweepConfig,
    SweepEngine,
    SweepPoint,
    build_sweep_plan,
    load_engine_llm_args,
)
from tensorrt_llm.bench.utils.data import (
    DatasetFormatError,
    create_dataset_from_stream,
    initialize_tokenizer,
)
from tensorrt_llm.commands._telemetry import TelemetryCommand
from tensorrt_llm.executor.rpc.rpc_common import RPCError
from tensorrt_llm.llmapi import CapacitySchedulerPolicy
from tensorrt_llm.logger import logger
from tensorrt_llm.sampling_params import SamplingParams

_KV_CACHE_FREE_GPU_MEM_FRACTION = 0.90


def _write_report(report_path: Path, report: dict) -> None:
    """Replace the report file in one step, so a reader never sees a partial one."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = report_path.with_name(report_path.name + ".partial")
    with open(partial_path, "w") as f:
        json.dump(report, f, indent=4)
    os.replace(partial_path, report_path)


def _build_engine_kwargs(
    engine: SweepEngine,
    llm_args_yaml: dict,
    sweep: SweepConfig,
    metadata: DatasetMetadata,
    bench_env: BenchmarkEnvironment,
) -> tuple[RuntimeConfig, dict]:
    """Resolve the LLM arguments of one engine, sized for all of its points."""
    config_path = None if engine.config is None else str(engine.config)
    params = {
        "backend": "pytorch",
        "extra_llm_api_options": config_path,
        "max_batch_size": engine.engine_max_batch_size,
        "max_num_tokens": engine.max_num_tokens,
        "tp": llm_args_yaml.get("tensor_parallel_size", 1),
        "pp": llm_args_yaml.get("pipeline_parallel_size", 1),
        "ep": llm_args_yaml.get("moe_expert_parallel_size"),
        "cluster_size": llm_args_yaml.get("moe_cluster_parallel_size"),
        "kv_cache_free_gpu_mem_fraction": _KV_CACHE_FREE_GPU_MEM_FRACTION,
        "enable_chunked_prefill": True,
        "target_input_len": metadata.avg_isl,
        "target_output_len": metadata.avg_osl,
    }
    exec_settings = get_settings(params, metadata, bench_env.model, bench_env.checkpoint_path)
    exec_settings["model"] = bench_env.model
    exec_settings["revision"] = bench_env.revision
    settings_config = exec_settings["settings_config"]
    settings_config["kv_cache_percent"] = _KV_CACHE_FREE_GPU_MEM_FRACTION
    settings_config["max_batch_size"] = engine.engine_max_batch_size
    if engine.max_num_tokens is not None:
        settings_config["max_num_tokens"] = engine.max_num_tokens
    settings_config["scheduler_policy"] = CapacitySchedulerPolicy.GUARANTEED_NO_EVICT
    settings_config["dynamic_max_batch_size"] = True
    exec_settings["extra_llm_api_options"] = config_path
    # The sweep sizes the engine for its points, so these win over the YAML.
    explicit_keys = {"max_batch_size"}
    if engine.max_num_tokens is not None:
        explicit_keys.add("max_num_tokens")
    exec_settings["explicit_cli_keys"] = explicit_keys
    runtime_config = RuntimeConfig(**exec_settings)

    kwargs = {"max_seq_len": sweep.max_seq_len or metadata.max_sequence_length}
    kwargs |= runtime_config.get_llm_args()
    kwargs["skip_tokenizer_init"] = True
    kwargs["backend"] = "pytorch"
    if "disable_mm_encoder" not in kwargs and not kwargs.get("mm_encoder_only", False):
        kwargs["disable_mm_encoder"] = True
    if bench_env.telemetry_config is not None:
        kwargs["telemetry_config"] = bench_env.telemetry_config

    cuda_graph_config = kwargs.get("cuda_graph_config")
    if cuda_graph_config is not None and not cuda_graph_config.get("batch_sizes"):
        cuda_graph_config = dict(cuda_graph_config)
        cuda_graph_config.pop("max_batch_size", None)
        cuda_graph_config["batch_sizes"] = engine.graph_batch_sizes
        kwargs["cuda_graph_config"] = cuda_graph_config

    # Always set, so a worker reused from an earlier engine does not keep that engine's value.
    env_overrides = dict(kwargs.get("env_overrides") or {})
    env_overrides[EXTRA_DRAFT_LENS_ENV] = ",".join(str(k) for k in engine.graph_draft_lens)
    kwargs["env_overrides"] = env_overrides
    return runtime_config, kwargs


def _engine_warnings(kwargs: dict) -> list[str]:
    """Settings that let one point change the result of a later one."""
    warnings = []
    kv_cache_config = kwargs.get("kv_cache_config")
    if isinstance(kv_cache_config, dict) and kv_cache_config.get("enable_block_reuse"):
        warnings.append(
            "kv_cache_config.enable_block_reuse is on: a point can reuse the KV cache blocks "
            "that earlier points left for the same prompts"
        )
    return warnings


def _run_benchmark(
    llm: LLM,
    requests: list[InferenceRequest],
    *,
    streaming: bool,
    concurrency: int,
    tokenizer: Optional[PreTrainedTokenizer],
    duration: Optional[int] = None,
) -> StatsKeeper:
    """Run ``requests`` against ``llm`` and return the collected statistics."""
    sampling_params = SamplingParams(end_id=-1, pad_id=-1, n=1, use_beam_search=False)
    statistics = asyncio.run(
        async_benchmark(
            llm,
            sampling_params,
            None,
            requests,
            streaming,
            concurrency,
            tokenizer=tokenizer,
            duration=duration,
        )
    )
    # The executor's iteration result is tied to the event loop asyncio.run just closed.
    llm._executor._iter_stats_result = None
    return statistics


def _run_point(
    llm: LLM,
    point: SweepPoint,
    sweep: SweepConfig,
    requests: list[InferenceRequest],
    tokenizer: Optional[PreTrainedTokenizer],
) -> tuple[StatsKeeper, dict[str, int]]:
    """Measure one point.

    Returns:
        The point's statistics, and its generation-only steps by whether a
        CUDA graph ran them (``replayed``) or not (``eager``).
    """
    executor = llm._executor
    if sweep.warmup > 0:
        _run_benchmark(
            llm,
            generate_warmup_dataset(requests, sweep.warmup),
            streaming=False,
            concurrency=point.concurrency,
            tokenizer=tokenizer,
        )
    before = executor.get_cuda_graph_step_counts()
    statistics = _run_benchmark(
        llm,
        requests,
        streaming=sweep.streaming,
        concurrency=point.concurrency,
        tokenizer=tokenizer,
        duration=sweep.duration,
    )
    after = executor.get_cuda_graph_step_counts()
    steps = {name: after.get(name, 0) - before.get(name, 0) for name in ("replayed", "eager")}
    return statistics, steps


def _point_entry(point: SweepPoint) -> dict:
    return {
        "id": point.id,
        "engine": point.engine_id,
        "concurrency": point.concurrency,
        "draft_len": point.draft_len,
        "status": "pending",
        "reasons": [],
    }


def _run_engine(
    engine: SweepEngine,
    llm_args_yaml: dict,
    sweep: SweepConfig,
    metadata: DatasetMetadata,
    requests: list[InferenceRequest],
    tokenizer: Optional[PreTrainedTokenizer],
    bench_env: BenchmarkEnvironment,
    engine_entry: dict,
    point_entries: dict[str, dict],
    max_eager_fraction: float,
    save: Callable[[], None],
) -> None:
    """Load one engine and measure its points, recording each outcome as it is known."""
    points = engine.points()

    def skip_pending(reason: str) -> None:
        for point in points:
            entry = point_entries[point.id]
            if entry["status"] == "pending":
                entry["status"] = "skipped"
                entry["reasons"].append(reason)

    llm = None
    try:
        try:
            runtime_config, kwargs = _build_engine_kwargs(
                engine, llm_args_yaml, sweep, metadata, bench_env
            )
            engine_entry["warnings"] = _engine_warnings(kwargs)
            load_start = time.monotonic()
            llm = get_llm(runtime_config, kwargs)
            engine_entry["load_seconds"] = time.monotonic() - load_start
            startup_metrics = llm.startup_metrics
            engine_config = llm._executor.get_engine_config()
        except Exception as error:
            # Whatever stops one engine from loading, the other engines still run.
            logger.error(f"Engine {engine.id} failed to load:\n{traceback.format_exc()}")
            engine_entry["status"] = "failed"
            engine_entry["error"] = f"{type(error).__name__}: {error}"
            skip_pending("the engine failed to load")
            return
        engine_entry["status"] = "ok"
        engine_entry["startup_metrics"] = startup_metrics
        save()

        for point in points:
            entry = point_entries[point.id]
            logger.info(f"Running sweep point {point.id}")
            if point.draft_len is not None:
                try:
                    llm._executor.set_draft_len_override(point.draft_len)
                except (RPCError, ValueError, RuntimeError, NotImplementedError) as error:
                    entry["status"] = "failed"
                    entry["reasons"].append(f"the draft length was rejected: {error}")
                    save()
                    continue
            start = time.monotonic()
            try:
                statistics, steps = _run_point(llm, point, sweep, requests, tokenizer)
            except Exception as error:
                # A point that dies mid-run leaves the engine in an unknown state.
                logger.error(f"Sweep point {point.id} failed:\n{traceback.format_exc()}")
                entry["status"] = "failed"
                entry["reasons"].append(f"{type(error).__name__}: {error}")
                skip_pending(f"point {point.id} failed on this engine")
                save()
                return
            entry["wall_seconds"] = time.monotonic() - start
            entry["cuda_graph_steps"] = steps
            if statistics.num_complete == 0:
                entry["reasons"].append("no request completed")
            total_steps = steps["replayed"] + steps["eager"]
            # Without CUDA graphs every step is eager by configuration.
            if kwargs.get("cuda_graph_config") is not None and total_steps > 0:
                eager_fraction = steps["eager"] / total_steps
                if eager_fraction > max_eager_fraction:
                    entry["reasons"].append(
                        f"{eager_fraction:.1%} of the generation-only steps ran without a CUDA "
                        "graph"
                    )
            if statistics.num_complete > 0:
                report_utility = ReportUtility(
                    statistics,
                    metadata,
                    runtime_config,
                    logger,
                    kwargs,
                    sweep.streaming,
                    startup_metrics=startup_metrics,
                    engine_config=engine_config,
                )
                entry["report"] = report_utility.get_statistics_dict()
                report_utility.report_statistics()
            entry["status"] = "invalid" if entry["reasons"] else "ok"
            save()
    finally:
        if llm is not None:
            llm.shutdown()
        # Drop the engine before the next one loads.
        llm = None
        gc.collect()


@click.command(name="sweep", cls=TelemetryCommand, telemetry_llm_startup=True)
@click.option(
    "--sweep_config",
    type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path, resolve_path=True),
    required=True,
    help="Path to the YAML sweep file: shared load settings and a list of engines, each with "
    "the concurrencies and, optionally, the speculative decoding draft lengths to measure.",
)
@click.option(
    "--report_json",
    type=click.Path(dir_okay=False, writable=True, path_type=Path, resolve_path=True),
    default=None,
    help="Path the sweep report is written to. It is rewritten after every point, so a sweep "
    "that is interrupted leaves the points measured so far.",
)
@click.option(
    "--plan",
    "plan_only",
    is_flag=True,
    default=False,
    help="Print the engine loads and points as JSON and exit without loading a model.",
)
@click.option(
    "--max_eager_fraction",
    type=click.FloatRange(0.0, 1.0),
    default=0.01,
    help="A point is reported invalid when more than this share of its generation-only steps "
    "ran without a CUDA graph.",
)
@click.pass_obj
def sweep_command(
    bench_env: BenchmarkEnvironment,
    sweep_config: Path,
    report_json: Optional[Path],
    plan_only: bool,
    max_eager_fraction: float,
) -> None:
    """Measure several concurrencies and draft lengths per engine load."""
    sweep_start = time.monotonic()
    try:
        sweep = SweepConfig.from_yaml(sweep_config)
        engine_llm_args = {engine.id: load_engine_llm_args(engine) for engine in sweep.engines}
    except (ValidationError, ValueError, OSError) as error:
        raise click.UsageError(f"Invalid sweep file {sweep_config}: {error}") from error
    if not sweep.dataset.is_file():
        raise click.UsageError(f"Dataset {sweep.dataset} does not exist.")

    plan = build_sweep_plan(sweep, engine_llm_args)
    problems = [
        f"{engine['id']}: {problem}" for engine in plan["engines"] for problem in engine["problems"]
    ]
    if plan_only:
        click.echo(json.dumps(plan, indent=4))
        sys.exit(1 if problems else 0)
    if problems:
        raise click.UsageError("The sweep cannot run:\n" + "\n".join(problems))
    if report_json is None:
        raise click.UsageError("--report_json is required unless --plan is given.")

    first_config = sweep.engines[0].config
    options = get_general_cli_options(
        {
            "extra_llm_api_options": None if first_config is None else str(first_config),
            "dataset": sweep.dataset,
            "num_requests": sweep.num_requests,
        },
        bench_env,
    )
    tokenizer = initialize_tokenizer(options.checkpoint_path, None, options.checkpoint_format)
    with open(options.dataset_path) as dataset:
        try:
            metadata, requests = create_dataset_from_stream(
                tokenizer,
                dataset,
                num_requests=options.num_requests,
                model_dir=options.checkpoint_path,
                model_type=options.model_type,
            )
        except DatasetFormatError as error:
            raise click.UsageError(str(error)) from error
    metadata.dataset_path = options.dataset_path
    logger.info(metadata.get_summary_for_print())
    multi_turn_tokenizer = tokenizer if any(r.is_multi_turn for r in requests) else None

    if bench_env.checkpoint_path is None:
        snapshot_download(options.model, revision=bench_env.revision)

    engine_entries = {
        engine.id: {"id": engine.id, "status": "pending", "plan": engine_plan}
        for engine, engine_plan in zip(sweep.engines, plan["engines"])
    }
    point_entries = {point.id: _point_entry(point) for point in sweep.points()}
    report = {
        "sweep_config": str(sweep_config),
        "engines": list(engine_entries.values()),
        "points": list(point_entries.values()),
    }

    def save() -> None:
        report["total_wall_seconds"] = time.monotonic() - sweep_start
        _write_report(report_json, report)

    save()
    try:
        for engine in sweep.engines:
            logger.info(f"Loading sweep engine {engine.id}")
            _run_engine(
                engine,
                engine_llm_args[engine.id],
                sweep,
                metadata,
                requests,
                multi_turn_tokenizer,
                bench_env,
                engine_entries[engine.id],
                point_entries,
                max_eager_fraction,
                save,
            )
            save()
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt, stopping the sweep...")
        for entry in point_entries.values():
            if entry["status"] == "pending":
                entry["status"] = "skipped"
                entry["reasons"].append("the sweep was interrupted")
        save()
    statuses = [entry["status"] for entry in point_entries.values()]
    logger.info(
        f"Sweep done: {statuses.count('ok')} of {len(statuses)} points ok. Report: {report_json}"
    )
    if any(status != "ok" for status in statuses):
        sys.exit(1)
