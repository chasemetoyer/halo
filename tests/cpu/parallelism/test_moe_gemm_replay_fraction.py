#!/usr/bin/env python
"""The expert GEMM replay's memory share: on at 0.5 when unset, off at 0, and off with a warning outside [0, 1)."""

import logging

import pytest

from halo.env import moe_gemm_replay_memory_fraction

KNOB = "HALO_MOE_GEMM_REPLAY_MEMORY_FRACTION"


def test_unset_replays_at_half_the_device(monkeypatch):
    monkeypatch.delenv(KNOB, raising=False)
    assert moe_gemm_replay_memory_fraction() == 0.5


@pytest.mark.parametrize(("raw", "fraction"), [("0", 0.0), ("0.25", 0.25), ("0.9", 0.9)])
def test_a_set_share_is_read(monkeypatch, raw, fraction):
    monkeypatch.setenv(KNOB, raw)
    assert moe_gemm_replay_memory_fraction() == fraction


@pytest.mark.parametrize("raw", ["1", "1.5", "-0.1"])
def test_a_share_outside_the_range_turns_the_replay_off(monkeypatch, caplog, raw):
    monkeypatch.setenv(KNOB, raw)
    with caplog.at_level(logging.WARNING, logger="halo.env"):
        assert moe_gemm_replay_memory_fraction() == 0.0
    assert KNOB in caplog.text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
