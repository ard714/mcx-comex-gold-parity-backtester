"""Config loading. The config is a plain nested dict read from YAML."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict, override: dict) -> dict:
    """Return a copy of `base` with `override` merged in recursively."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if cfg.get("base"):
        # a config may inherit from another and override only what differs
        base_path = Path(path).parent / cfg.pop("base")
        with open(base_path, "r", encoding="utf-8") as fh:
            cfg = deep_merge(yaml.safe_load(fh), cfg)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    validate(cfg)
    return cfg


def default_config_path() -> Path:
    return Path(__file__).resolve().parent.parent / "configs" / "gold_spread.yaml"


def get(cfg: dict, dotted: str, default: Any = None) -> Any:
    cur: Any = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


REQUIRED = [
    "data.source", "alignment.mode", "fair_value.purity", "duty.table",
    "contracts.mcx", "contracts.comex", "sizing.mcx_contract", "costs.mcx",
    "signal_rules.z_in", "walk_forward.train_months",
]


def validate(cfg: dict) -> None:
    missing = [k for k in REQUIRED if get(cfg, k) is None]
    if missing:
        raise ValueError(f"config is missing required keys: {missing}")
    if cfg["data"]["source"] not in ("synthetic", "files"):
        raise ValueError("data.source must be 'synthetic' or 'files'")
    if cfg["alignment"]["mode"] not in ("bars", "daily_snapshot"):
        raise ValueError("alignment.mode must be 'bars' or 'daily_snapshot'")
    if cfg["rolls"]["adjustment"] not in ("ratio", "difference"):
        raise ValueError("rolls.adjustment must be 'ratio' or 'difference'")
    if cfg["execution"]["price"] not in ("next_close", "next_open"):
        raise ValueError("execution.price must be 'next_close' or 'next_open'")
    r = cfg["signal_rules"]
    if not (0 <= abs(r["z_out"]) < r["z_in"] < r["z_stop"]):
        raise ValueError("need |z_out| < z_in < z_stop")
