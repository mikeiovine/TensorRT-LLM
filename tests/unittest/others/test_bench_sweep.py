# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from tensorrt_llm.bench.dataclasses.sweep import (
    SweepConfig,
    SweepEngine,
    build_sweep_plan,
    load_engine_llm_args,
)

pytestmark = pytest.mark.cpu_only


def _write_sweep(tmp_path: Path, engines: list[dict]) -> Path:
    path = tmp_path / "sweep.yaml"
    path.write_text(yaml.safe_dump({"dataset": "data.jsonl", "engines": engines}))
    return path


def test_points_cross_concurrency_with_draft_len():
    engine = SweepEngine(id="mtp", concurrency=[1, 8], draft_len=[3, 1])
    assert [point.id for point in engine.points()] == [
        "mtp/c1/k3",
        "mtp/c8/k3",
        "mtp/c1/k1",
        "mtp/c8/k1",
    ]
    assert engine.engine_max_batch_size == 8
    assert engine.graph_batch_sizes == [1, 8]
    assert engine.graph_draft_lens == [1, 3]


def test_points_without_draft_len_keep_the_configured_one():
    engine = SweepEngine(id="base", concurrency=[4, 2], max_batch_size=16)
    points = engine.points()
    assert [point.id for point in points] == ["base/c4", "base/c2"]
    assert all(point.draft_len is None for point in points)
    assert engine.engine_max_batch_size == 16
    assert engine.graph_draft_lens == []


@pytest.mark.parametrize(
    "fields",
    [
        {"concurrency": []},
        {"concurrency": [2, 2]},
        {"concurrency": [0]},
        {"concurrency": [8], "draft_len": [1, 1]},
        {"concurrency": [8], "max_batch_size": 4},
        {"concurrency": [8], "unknown_field": 1},
    ],
)
def test_engine_rejects_invalid_fields(fields: dict):
    with pytest.raises(ValidationError):
        SweepEngine(id="engine", **fields)


def test_from_yaml_resolves_paths_against_the_sweep_file(tmp_path: Path):
    path = _write_sweep(
        tmp_path,
        [
            {"id": "a", "config": "configs/a.yaml", "concurrency": [1]},
            {"id": "b", "concurrency": [2]},
        ],
    )
    sweep = SweepConfig.from_yaml(path)
    assert sweep.dataset == tmp_path / "data.jsonl"
    assert sweep.engines[0].config == tmp_path / "configs" / "a.yaml"
    assert sweep.engines[1].config is None
    assert [point.id for point in sweep.points()] == ["a/c1", "b/c2"]


def test_from_yaml_rejects_repeated_engine_ids(tmp_path: Path):
    path = _write_sweep(
        tmp_path, [{"id": "a", "concurrency": [1]}, {"id": "a", "concurrency": [2]}]
    )
    with pytest.raises(ValidationError):
        SweepConfig.from_yaml(path)


@pytest.mark.parametrize(
    "llm_args,expected",
    [
        ({"speculative_config": {"decoding_type": "MTP", "max_draft_len": 3}}, 0),
        ({"speculative_config": {"decoding_type": "MTP"}}, 0),
        ({}, 1),
        ({"speculative_config": {"decoding_type": "MTP", "max_draft_len": 2}}, 1),
        (
            {
                "speculative_config": {
                    "decoding_type": "MTP",
                    "max_draft_len": 3,
                    "draft_len_schedule": {4: 3, 8: 1},
                }
            },
            1,
        ),
    ],
)
def test_plan_reports_configs_that_cannot_sweep_draft_len(llm_args: dict, expected: int):
    sweep = SweepConfig(
        dataset=Path("data.jsonl"),
        engines=[SweepEngine(id="spec", concurrency=[1, 8], draft_len=[1, 3])],
    )
    plan = build_sweep_plan(sweep, {"spec": llm_args})
    assert plan["engine_loads"] == 1
    assert plan["num_points"] == 4
    engine_plan = plan["engines"][0]
    assert engine_plan["cuda_graph_batch_sizes"] == [1, 8]
    assert engine_plan["cuda_graph_draft_lens"] == [1, 3]
    assert len(engine_plan["problems"]) == expected


def test_load_engine_llm_args(tmp_path: Path):
    config = tmp_path / "engine.yaml"
    config.write_text("max_batch_size: 8\n")
    assert load_engine_llm_args(SweepEngine(id="a", config=config, concurrency=[1])) == {
        "max_batch_size": 8
    }
    assert load_engine_llm_args(SweepEngine(id="b", concurrency=[1])) == {}
    config.write_text("- not a mapping\n")
    with pytest.raises(ValueError, match="mapping"):
        load_engine_llm_args(SweepEngine(id="c", config=config, concurrency=[1]))
