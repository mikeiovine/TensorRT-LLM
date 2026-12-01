# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Description of a ``trtllm-bench sweep``: the engines to load and the points each one runs."""

from pathlib import Path
from typing import NamedTuple, Optional

import yaml
from pydantic import Field, NonNegativeInt, PositiveInt, field_validator, model_validator

from tensorrt_llm.llmapi.utils import StrictBaseModel


class SweepPoint(NamedTuple):
    """One measurement: a concurrency and, optionally, a draft length on one engine."""

    engine_id: str
    concurrency: int
    draft_len: Optional[int]

    @property
    def id(self) -> str:
        """Name of the point in the report."""
        suffix = "" if self.draft_len is None else f"/k{self.draft_len}"
        return f"{self.engine_id}/c{self.concurrency}{suffix}"


class SweepEngine(StrictBaseModel):
    """One engine load and the points measured on it."""

    id: str = Field(
        min_length=1,
        description="Name of this engine in the report. Unique within the sweep.",
    )
    config: Optional[Path] = Field(
        default=None,
        description="LLM API YAML configuration of this engine, as --config takes. A relative "
        "path is resolved against the sweep file.",
    )
    concurrency: list[PositiveInt] = Field(
        min_length=1,
        description="Concurrency of each point. The engine is built for the largest value and "
        "captures decode CUDA graphs for every value.",
    )
    draft_len: Optional[list[NonNegativeInt]] = Field(
        default=None,
        min_length=1,
        description="Speculative decoding draft length of each point, at most the configured "
        "draft length. Every concurrency runs with every draft length. Needs MTP or EAGLE3 "
        "one-model decoding. Omit to decode with the configured draft length only.",
    )
    max_batch_size: Optional[PositiveInt] = Field(
        default=None,
        description="max_batch_size of the engine. Defaults to the largest concurrency.",
    )
    max_num_tokens: Optional[PositiveInt] = Field(
        default=None,
        description="max_num_tokens of the engine. Defaults to the benchmark heuristic.",
    )

    @field_validator("concurrency", "draft_len")
    @classmethod
    def validate_no_repeats(cls, v: Optional[list[int]]) -> Optional[list[int]]:
        """Reject a repeated value, which would measure the same point twice."""
        if v is not None and len(set(v)) != len(v):
            raise ValueError("values must not repeat")
        return v

    @model_validator(mode="after")
    def validate_max_batch_size(self) -> "SweepEngine":
        """Reject a max_batch_size that cannot hold the largest concurrency."""
        if self.max_batch_size is not None and self.max_batch_size < max(self.concurrency):
            raise ValueError(
                f"max_batch_size={self.max_batch_size} is below the largest concurrency "
                f"{max(self.concurrency)}"
            )
        return self

    @property
    def engine_max_batch_size(self) -> int:
        """max_batch_size the engine is built with."""
        return self.max_batch_size or max(self.concurrency)

    @property
    def graph_batch_sizes(self) -> list[int]:
        """Decode CUDA graph batch sizes that cover every point."""
        return sorted(self.concurrency)

    @property
    def graph_draft_lens(self) -> list[int]:
        """Draft lengths that need decode CUDA graphs besides the configured one."""
        return sorted(self.draft_len or [])

    def points(self) -> list[SweepPoint]:
        """Points of this engine, in run order."""
        draft_lens: list[Optional[int]] = list(self.draft_len) if self.draft_len else [None]
        return [
            SweepPoint(self.id, concurrency, draft_len)
            for draft_len in draft_lens
            for concurrency in self.concurrency
        ]

    def config_problems(self, llm_args: dict) -> list[str]:
        """Reasons the engine's YAML configuration cannot serve these points.

        Only what the YAML states is checked; defaults a model fills in later
        are checked by the engine when a point sets its draft length.

        Args:
            llm_args: The parsed ``config`` file; empty without one.
        """
        if self.draft_len is None:
            return []
        spec_config = llm_args.get("speculative_config")
        if not isinstance(spec_config, dict):
            return ["draft_len needs a speculative_config in the engine configuration"]
        problems = []
        if spec_config.get("draft_len_schedule") is not None:
            problems.append("draft_len cannot be combined with a draft_len_schedule")
        max_draft_len = spec_config.get("max_draft_len")
        if isinstance(max_draft_len, int) and max(self.draft_len) > max_draft_len:
            problems.append(
                f"draft_len {max(self.draft_len)} exceeds speculative_config.max_draft_len "
                f"{max_draft_len}"
            )
        return problems


class SweepConfig(StrictBaseModel):
    """A benchmark sweep: shared load settings and the engines to measure."""

    dataset: Path = Field(
        description="Dataset every point runs. A relative path is resolved against the sweep file."
    )
    num_requests: NonNegativeInt = Field(
        default=0,
        description="Requests per point. 0 runs the whole dataset.",
    )
    duration: Optional[PositiveInt] = Field(
        default=None,
        description="Maximum run time of a point in seconds. A point stops at whichever of "
        "num_requests and duration is hit first.",
    )
    warmup: NonNegativeInt = Field(
        default=2,
        description="Warmup requests before each point.",
    )
    streaming: bool = Field(default=False, description="Run the points in streaming mode.")
    max_seq_len: Optional[PositiveInt] = Field(
        default=None,
        description="max_seq_len of every engine. Defaults to the longest dataset sequence.",
    )
    engines: list[SweepEngine] = Field(
        min_length=1,
        description="Engines to load, one after another. Each is loaded once.",
    )

    @model_validator(mode="after")
    def validate_unique_engine_ids(self) -> "SweepConfig":
        """Reject engines that would share a name in the report."""
        ids = [engine.id for engine in self.engines]
        if len(set(ids)) != len(ids):
            raise ValueError("engine ids must be unique")
        return self

    @classmethod
    def from_yaml(cls, path: Path) -> "SweepConfig":
        """Load a sweep file, resolving its relative paths against the file's directory."""
        with open(path) as f:
            sweep = cls.model_validate(yaml.safe_load(f))
        base = path.resolve().parent
        engines = [
            engine.model_copy(update={"config": base / engine.config})
            if engine.config is not None
            else engine
            for engine in sweep.engines
        ]
        return sweep.model_copy(update={"dataset": base / sweep.dataset, "engines": engines})

    def points(self) -> list[SweepPoint]:
        """Every point of the sweep, in run order."""
        return [point for engine in self.engines for point in engine.points()]


def load_engine_llm_args(engine: SweepEngine) -> dict:
    """Read the engine's YAML configuration; empty without one.

    Raises:
        ValueError: The file root is not a mapping.
    """
    if engine.config is None:
        return {}
    with open(engine.config) as f:
        llm_args = yaml.safe_load(f)
    if llm_args is None:
        return {}
    if not isinstance(llm_args, dict):
        raise ValueError(f"{engine.config}: the configuration file root must be a mapping")
    return llm_args


def build_sweep_plan(sweep: SweepConfig, engine_llm_args: dict[str, dict]) -> dict:
    """Describe what the sweep loads and runs, without loading anything.

    Args:
        sweep: The sweep to describe.
        engine_llm_args: Each engine's parsed YAML configuration, by engine id.

    Returns:
        A JSON-serializable summary with one entry per engine. An engine's
        ``problems`` list is empty when its configuration can serve its points.
    """
    engines = []
    for engine in sweep.engines:
        engines.append(
            {
                "id": engine.id,
                "config": None if engine.config is None else str(engine.config),
                "max_batch_size": engine.engine_max_batch_size,
                "cuda_graph_batch_sizes": engine.graph_batch_sizes,
                "cuda_graph_draft_lens": engine.graph_draft_lens,
                "points": [point.id for point in engine.points()],
                "problems": engine.config_problems(engine_llm_args[engine.id]),
            }
        )
    return {
        "engine_loads": len(engines),
        "num_points": len(sweep.points()),
        "engines": engines,
    }
