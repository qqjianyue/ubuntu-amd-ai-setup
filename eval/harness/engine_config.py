"""Read and validate engine-*/config/eval.json (+ optional baselines/<name>.json overlay).

一个引擎的评测配置分两层：

- ``config/eval.json``：基线无关的部分（引擎身份、适配器、endpoint、套件是否适用、
  repeats/checks/cases 的测量参数）。**不含** ``limits`` 等随部署基线变化的字段。
- ``config/baselines/<name>.json``：基线 overlay，只声明 ``engine_meta.profile``、
  ``limits``（max_context/max_streams）、``suites.concurrency.levels``、
  ``suites.single.cases`` 这类"换了 llm.conf 就会变"的字段，并用 ``llm_conf``
  记下对应启动配置的 (ctx_size, parallel_slots) 指纹。

两层深合并后才是完整配置，且完整配置必须通过 ``eval-config.schema.json``。
``config/baselines/active`` 指向当前活动的基线名；``load_engine_config(path, baseline)``
可显式覆盖。没有 baselines 目录的引擎（vLLM/Strata 目前如此）保持单文件语义。
"""
from __future__ import annotations

import json
from pathlib import Path

from . import schema_check

BASELINE_DIRNAME = "baselines"
ACTIVE_BASELINE_FILE = "active"
_PRIVATE_KEY = "_provenance"
_OVERLAY_PAYLOAD_KEYS = ("engine_meta", "limits", "suites")


def load_engine_config(path, baseline: str | None = None) -> dict:
    """Load eval.json, deep-merge the selected baseline overlay, then validate the result."""
    path = Path(path)
    base = _read_json(path)
    config_dir = path.parent
    name = baseline or active_baseline_name(config_dir)
    overlay_path = None
    if name:
        overlay_path = config_dir / BASELINE_DIRNAME / f"{name}.json"
        if not overlay_path.is_file():
            available = ", ".join(baseline_names(config_dir)) or "(none)"
            raise ValueError(
                f"unknown eval baseline {name!r} for {path} (available: {available})")
        overlay = load_baseline_overlay(overlay_path)
        if overlay["baseline"] != name:
            raise ValueError(
                f"{overlay_path} declares baseline={overlay['baseline']!r}, expected {name!r}")
        config = _merge(base, {k: overlay[k] for k in _OVERLAY_PAYLOAD_KEYS if k in overlay})
    else:
        config = base
    errors = schema_check.validate(public_config(config), load_schema_eval_config())
    if errors:
        where = f"{path} (+ {BASELINE_DIRNAME}/{name}.json)" if name else str(path)
        raise ValueError(f"eval config schema errors ({where}):\n" + "\n".join(errors[:20]))
    config[_PRIVATE_KEY] = {
        "config_ref": config_ref(config, name),
        "baseline": name,
        "overlay": overlay_path.as_posix() if overlay_path else None,
    }
    return config


def load_schema_eval_config() -> dict:
    return schema_check.load_schema("eval-config.schema.json")


def public_config(config: dict) -> dict:
    """Drop harness-private keys (``_provenance``) so the dict can be validated/re-serialized."""
    return {k: v for k, v in config.items() if not str(k).startswith("_")}


def active_baseline_name(config_dir) -> str | None:
    marker = Path(config_dir) / BASELINE_DIRNAME / ACTIVE_BASELINE_FILE
    if not marker.is_file():
        return None
    name = marker.read_text(encoding="utf-8").strip()
    return name or None


def baseline_names(config_dir) -> list[str]:
    bdir = Path(config_dir) / BASELINE_DIRNAME
    if not bdir.is_dir():
        return []
    return sorted(p.stem for p in bdir.glob("*.json"))


def load_baseline_overlay(path) -> dict:
    overlay = _read_json(Path(path))
    errors = schema_check.validate(overlay, schema_check.load_schema("eval-baseline.schema.json"))
    if errors:
        raise ValueError(
            f"baseline overlay schema errors ({path}):\n" + "\n".join(errors[:20]))
    return overlay


def config_ref(config: dict, name: str | None) -> str:
    ref = f"{config['engine']}/config/eval.json"
    return f"{ref}#{BASELINE_DIRNAME}/{name}.json" if name else ref


def _read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _merge(base, overlay):
    out = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


_ENGINE_META_STR_KEYS = ("quant", "kv_dtype", "speculative", "profile")


def build_engine_meta(config: dict, adapter_meta: dict | None = None) -> dict:
    """Assemble summary.run.engine metadata (SPEC §5.6).

    Static declarations come from ``engine_meta`` in eval.json (+ baseline overlay);
    dynamic/adapter-known values (e.g. Strata active profile) override them.
    """
    endpoint = config["endpoint"]
    prov = config.get(_PRIVATE_KEY) or {}
    meta = {
        "id": config["engine"],
        "adapter": config["adapter"],
        "model": endpoint["model"],
        "config_ref": prov.get("config_ref") or config_ref(config, None),
        "max_context": config["limits"]["max_context"],
    }
    if prov.get("baseline"):
        meta["baseline"] = prov["baseline"]
    if config.get("engine_conf"):
        meta["engine_conf"] = config["engine_conf"]
    declared = config.get("engine_meta") or {}
    for key in _ENGINE_META_STR_KEYS:
        value = declared.get(key)
        if isinstance(value, str) and value:
            meta[key] = value
    for key in _ENGINE_META_STR_KEYS:
        value = (adapter_meta or {}).get(key)
        if isinstance(value, str) and value:
            meta[key] = value
    runtime = (adapter_meta or {}).get("runtime")
    if isinstance(runtime, dict) and runtime:
        meta["runtime"] = runtime
    return meta
