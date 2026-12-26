#!/usr/bin/env python3
"""llm-eval harness CLI (eval/SPEC.md, llm-eval/v1).

The harness always runs on the local client; only target-host evidence
(VRAM/RAM sampling and ``deployment_probe``) is collected over SSH:

    python eval/harness/cli.py run --engine engine-vllm-rocm --suite smoke [--tag smoke]

``run-local`` is an in-process entry point used by offline tests; it never
uploads anything to the target host.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.harness import remote_exec, runtime  # noqa: E402
from eval.harness.engine_config import load_engine_config  # noqa: E402

SSH_OPTS = remote_exec.SSH_OPTS
ENGINE_RE = re.compile(r"^engine-[a-z0-9-]+$")
TAG_RE = re.compile(r"^[A-Za-z0-9._-]+$")
SSH_TARGET_RE = re.compile(r"^[A-Za-z0-9._@-]+$")
IMPLEMENTED_SUITES = ("smoke", "single", "ref440257", "concurrency", "spec_stats", "conformance", "quality")
RESOURCE_SUITES = frozenset({"single", "ref440257", "concurrency", "spec_stats", "quality"})
EXACT_ENCODER_SUITES = frozenset({"single", "ref440257", "quality"})


def _err(message: str) -> None:
    print("ERROR: " + message, file=sys.stderr)


def _parse_kv(text: str) -> dict:
    values = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def read_ssh_target(repo_root: Path) -> str:
    """Priority: env SSH_TARGET > config/secret user + config/ubuntu.conf server > 'ubuntu'.

    Only the user name is taken from the private config; the password is never read into output.
    """
    env_target = os.environ.get("SSH_TARGET")
    if env_target:
        return env_target
    user = None
    server = None
    private = repo_root / "config" / "secret" / "ubuntu-private.conf"
    if private.is_file():
        user = _parse_kv(private.read_text(encoding="utf-8", errors="replace")).get("user")
    public = repo_root / "config" / "ubuntu.conf"
    if public.is_file():
        server = _parse_kv(public.read_text(encoding="utf-8", errors="replace")).get("server")
    if user and server:
        return f"{user}@{server}"
    return "ubuntu"


def _ssh_run(target: str, remote_cmd: str, input_bytes: bytes | None = None,
             timeout: float = 120.0) -> bytes:
    proc = subprocess.run(
        ["ssh", *SSH_OPTS, target, remote_cmd],
        input=input_bytes, capture_output=True, timeout=timeout,
    )
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(
            f"ssh command failed (exit {proc.returncode}): {remote_cmd}: {stderr or '(no stderr)'}"
        )
    return proc.stdout


def cmd_run_local(args, config_override: dict | None = None) -> int:
    from eval.harness.result import write_result
    from eval.harness.suites import conformance as conformance_suite
    from eval.harness.suites import concurrency as concurrency_suite
    from eval.harness.suites import ref440257 as ref440257_suite
    from eval.harness.suites import single as single_suite
    from eval.harness.suites import smoke as smoke_suite
    from eval.harness.suites import spec_stats as spec_stats_suite
    from eval.harness.suites import quality as quality_suite

    try:
        config = config_override if config_override is not None else load_engine_config(
            args.config, getattr(args, "baseline", None))
    except Exception as exc:  # noqa: BLE001
        _err(str(exc))
        return 1
    if args.suite not in IMPLEMENTED_SUITES:
        _err(f"suite not implemented yet: {args.suite}")
        return 1
    node = (config.get("suites") or {}).get(args.suite) or {}
    if not node.get("enabled"):
        _err(f"suite {args.suite} is enabled=false for {config['engine']}: "
             f"{node.get('reason', 'no reason')}")
        return 1
    out_path = Path(args.out_dir)
    if out_path.exists() and any(out_path.iterdir()):
        _err(f"result directory already exists and is not empty: {out_path}")
        return 1
    try:
        if args.suite == "smoke":
            summary, rows = smoke_suite.run_smoke(config, args.run_id, args.tag)
        elif args.suite == "single":
            summary, rows = single_suite.run_single(config, args.run_id, args.tag)
        elif args.suite == "ref440257":
            summary, rows = ref440257_suite.run_ref440257(config, args.run_id, args.tag)
        elif args.suite == "spec_stats":
            summary, rows = spec_stats_suite.run_spec_stats(config, args.run_id, args.tag)
        elif args.suite == "conformance":
            summary, rows = conformance_suite.run_conformance(config, args.run_id, args.tag)
        elif args.suite == "quality":
            summary, rows = quality_suite.run_quality(config, args.run_id, args.tag)
        else:
            summary, rows = concurrency_suite.run_concurrency(config, args.run_id, args.tag)
        ctx = runtime.get()
        if ctx.notes:
            summary["run"]["env"]["notes"] = ctx.notes
        write_result(args.out_dir, summary, rows)
    except Exception as exc:  # noqa: BLE001
        _err(str(exc))
        return 1
    for row in rows:
        if row.get("kind") == "batch-summary":
            passed = row["ok"] == f"{row['streams']}/{row['streams']}"
            mark = "PASS" if passed else "FAIL"
            line = (
                f"[{mark}] {row['case']}-r{row['trial']} batch "
                f"streams={row['streams']} ok={row['ok']}"
            )
        else:
            mark = "PASS" if row["checks"]["passed"] else "FAIL"
            line = f"[{mark}] {row['name']}"
        if row.get("error"):
            line += f": {row['error']}"
        print(line, flush=True)
    total_passed = sum(case["checks"]["passed"] for case in summary["cases"])
    total = sum(case["checks"]["total"] for case in summary["cases"])
    print(f"checks: {total_passed}/{total} passed; "
          f"result written to {args.out_dir}", flush=True)
    return 0 if summary["checks"]["passed"] else 2


def resolve_client_base_url(config: dict) -> tuple[str | None, str | None]:
    """LAN URL for local evaluation: explicit client_base_url, else ubuntu.conf server + port."""
    endpoint = config["endpoint"]
    url = endpoint.get("client_base_url")
    if not url:
        server = None
        public = REPO_ROOT / "config" / "ubuntu.conf"
        if public.is_file():
            server = _parse_kv(public.read_text(encoding="utf-8", errors="replace")).get("server")
        port = urlsplit(endpoint["base_url"]).port
        if server and port:
            url = f"http://{server}:{port}"
    if not url:
        return None, "cannot determine client_base_url (set endpoint.client_base_url or config/ubuntu.conf server)"
    parts = urlsplit(url)
    if parts.scheme != "http" or not parts.hostname or not parts.port:
        return None, f"invalid client_base_url: {url!r}"
    return url, None


def preflight_local_env(config: dict, target: str, suite: str,
                        client_url: str, need_resource_sample: bool = True) -> dict:
    """Check local prerequisites; return {ok, target_host, api_key, hints}."""
    hints: list[str] = []
    ok = True
    target_host = None
    api_key = None

    def report(label: str, passed: bool, hint: str | None = None) -> None:
        nonlocal ok
        print(f"[{'OK' if passed else '缺失'}] {label}", flush=True)
        if not passed:
            ok = False
            if hint:
                hints.append(hint)

    report(f"Python >=3.10 (当前 {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro})",
           sys.version_info >= (3, 10), "请安装 Python 3.10 或更高版本（仅标准库，其余按需）")

    ssh_bin = shutil.which("ssh")
    report(f"SSH 客户端 ({ssh_bin or '未找到'})", bool(ssh_bin),
           "请安装 OpenSSH 客户端（Windows 可在「可选功能」中启用 OpenSSH 客户端）")
    if ssh_bin:
        try:
            target_host = remote_exec.remote_hostname(target)
            report(f"SSH 免密连接目标机 ({target} -> {target_host})", True)
        except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
            report(f"SSH 免密连接目标机 ({target})", False,
                   "请配置 SSH 免密登录或设置 SSH_TARGET=user@host；参考 README「环境备忘（Windows 侧）」："
                   f" {exc}")

    parts = urlsplit(client_url)
    try:
        with socket.create_connection((parts.hostname, parts.port), timeout=3):
            report(f"HTTP API 可达 ({client_url})", True)
    except OSError as exc:
        report(f"HTTP API 可达 ({client_url})", False,
               f"请确认目标服务已启动、监听 0.0.0.0 且防火墙放行 {parts.port} 端口"
               f"（可在目标机跑 ss -ltnp | grep {parts.port}；当前错误 {exc}）")

    env_name = config["endpoint"].get("api_key_env")
    local_key_file = config["endpoint"].get("local_api_key_file")
    if env_name and os.environ.get(env_name):
        api_key = os.environ[env_name].strip()
        report(f"API key（本地环境变量 {env_name}）", bool(api_key))
    elif local_key_file:
        try:
            api_key = Path(local_key_file).expanduser().read_text(encoding="utf-8").strip()
        except OSError:
            api_key = None
        report(f"API key（本地文件 {local_key_file}）", bool(api_key),
               f"请创建本地 key 文件 {local_key_file}，或设置 {env_name or 'EVAL_API_KEY'} 环境变量")
    elif ssh_bin and target_host:
        api_key, key_err = remote_exec.read_remote_key(
            target, config["endpoint"].get("api_key_file"))
        report("API key（经 SSH 从远端内存读取）", bool(api_key), key_err)
    else:
        report("API key", False, "请设置本地环境变量或修复 SSH 以读取远端 api_key_file")

    if suite in RESOURCE_SUITES and need_resource_sample:
        try:
            ver = remote_exec._ssh_text(target, "python3 --version", timeout=20.0).strip()
            report(f"远端资源采集器 ({ver})", True)
        except (OSError, subprocess.SubprocessError, RuntimeError):
            report("远端资源采集器（python3）", False,
                   "目标机需要 python3 以读取 /sys/class/drm 与 /proc/meminfo；"
                   "或加 --no-resource-sample 跳过临场资源采集")

    if suite in EXACT_ENCODER_SUITES and config["adapter"] == "strata":
        missing_pkgs = []
        for pkg in ("jinja2", "regex"):
            try:
                __import__(pkg)
            except ImportError:
                missing_pkgs.append(pkg)
        report("Strata 本地编码器依赖 (jinja2, regex)", not missing_pkgs,
               "请执行 pip install jinja2 regex（仅 Strata text_exact 精确编码需要）")
        mirror = config.get("remote", {}).get("local_encoder_dir") or \
            "engine-strata-rdna3/data/tokenizer-mirror"
        required = [
            "serve/frontend.py", "serve/qwen4_dialect.py", "tools/strata_tokenizer.py",
            "tokenizer/vocab.json", "tokenizer/merges.txt",
            "tokenizer/token_type.json", "tokenizer/chat_template.jinja", "run-meta.json",
        ]
        missing = [name for name in required if not (REPO_ROOT / mirror / name).is_file()]
        report(f"Strata 本机 tokenizer 镜像 ({mirror})", not missing,
               "请执行 python eval/harness/cli.py sync-encoder --engine engine-strata-rdna3 "
               "同步服务端同款 tokenizer 与 chat template")

    if hints:
        print("本地环境不满足，请按下列提示安装/配置后重试：", flush=True)
        for hint in hints:
            print(f"  - {hint}", flush=True)
    return {"ok": ok, "target_host": target_host or target, "api_key": api_key, "hints": hints}


def cmd_run_local_mode(args, local_args, config: dict, suite: str, target: str) -> int:
    """Split execution: suites on the local client, /proc + /sys evidence on target."""
    client_url, err = resolve_client_base_url(config)
    if err:
        _err(err)
        return 1
    need_sample = suite in RESOURCE_SUITES and not args.no_resource_sample
    pre = preflight_local_env(config, target, suite, client_url,
                              need_resource_sample=need_sample)
    if not pre["ok"]:
        return 1

    feed = None
    try:
        if suite in RESOURCE_SUITES and not args.no_resource_sample:
            feed = remote_exec.RemoteSampleFeed(target).start()
        if suite == "smoke":
            probe_collector = lambda pattern: remote_exec.remote_probe(pattern, target)
            sample_feed = None
        else:
            probe_collector = None
            sample_feed = feed
        runtime.configure(
            mode="local",
            target_host=pre["target_host"],
            base_url=client_url,
            api_key=pre["api_key"],
            sample_feed=sample_feed,
            probe_collector=probe_collector,
            notes="harness executed locally over HTTP API; VRAM/RAM sampled on target host",
        )
        local_config = dict(config, endpoint=dict(config["endpoint"], base_url=client_url))
        return cmd_run_local(local_args, config_override=local_config)
    except RuntimeError as exc:
        _err(str(exc))
        return 1
    finally:
        if feed is not None:
            feed.stop()
        runtime.reset()


def cmd_run(args) -> int:
    engine = args.engine
    if not ENGINE_RE.match(engine):
        _err(f"unsafe --engine name: {engine!r}")
        return 1
    if args.tag is None:
        args.tag = args.suite
    if not TAG_RE.match(args.tag):
        _err("--tag may only contain letters, digits, '.', '_' and '-'")
        return 1
    cfg_path = REPO_ROOT / engine / "config" / "eval.json"
    if not cfg_path.is_file():
        _err(f"engine eval config not found: {cfg_path}")
        return 1
    if args.baseline is not None and not TAG_RE.match(args.baseline):
        _err("--baseline may only contain letters, digits, '.', '_' and '-'")
        return 1
    try:
        config = load_engine_config(cfg_path, args.baseline)
    except Exception as exc:  # noqa: BLE001
        _err(str(exc))
        return 1
    if config.get("engine") != engine:
        _err(f"eval config engine={config.get('engine')!r} does not match --engine {engine!r}")
        return 1
    prov = config.get("_provenance") or {}
    print(f"eval config: {prov.get('config_ref', cfg_path.name)}", flush=True)
    suite = args.suite
    if suite not in IMPLEMENTED_SUITES:
        _err(f"suite not implemented yet: {suite} (implemented: {', '.join(IMPLEMENTED_SUITES)})")
        return 1
    node = (config.get("suites") or {}).get(suite) or {}
    if not node.get("enabled"):
        _err(f"suite {suite} not applicable for {engine}: {node.get('reason', 'enabled=false')}")
        return 1

    target = args.ssh_target or read_ssh_target(REPO_ROOT)
    if not SSH_TARGET_RE.match(target):
        _err(f"unsafe ssh target: {target!r}")
        return 1

    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    run_dir_name = f"{stamp}-{args.tag}"
    run_id = f"{engine}/{run_dir_name}"
    result_dir = REPO_ROOT / "eval" / "results" / engine / run_dir_name
    if result_dir.exists():
        _err(f"result directory already exists (choose another --tag): {result_dir}")
        return 1

    local_args = argparse.Namespace(
        config=str(cfg_path), suite=suite, run_id=run_id,
        tag=args.tag, out_dir=str(result_dir),
    )
    rc = cmd_run_local_mode(args, local_args, config, suite, target)
    if rc in (0, 2):
        print(f"run: {run_id}")
        print(f"result: {result_dir}")
    return rc


def cmd_sync_encoder(args) -> int:
    """Mirror Strata's server-side tokenizer + chat template to the local client."""
    engine = args.engine
    if engine != "engine-strata-rdna3":
        _err("sync-encoder only applies to engine-strata-rdna3")
        return 1
    cfg_path = REPO_ROOT / engine / "config" / "eval.json"
    if not cfg_path.is_file():
        _err(f"engine eval config not found: {cfg_path}")
        return 1
    try:
        config = load_engine_config(cfg_path)
    except Exception as exc:  # noqa: BLE001
        _err(str(exc))
        return 1
    remote = config["remote"]
    mirror_rel = remote.get("local_encoder_dir") or "engine-strata-rdna3/data/tokenizer-mirror"
    if ".." in mirror_rel.split("/") or not TAG_RE.match(mirror_rel.replace("/", "")):
        _err(f"unsafe local_encoder_dir: {mirror_rel!r}")
        return 1
    mirror = REPO_ROOT / mirror_rel
    target = args.ssh_target or read_ssh_target(REPO_ROOT)
    if not SSH_TARGET_RE.match(target):
        _err(f"unsafe ssh target: {target!r}")
        return 1
    try:
        run_dir = remote["run_dir"]
        active = remote_exec._ssh_text(
            target, f"cat {remote_exec._remote_path(run_dir + '/active-profile')} 2>/dev/null || true",
            timeout=20.0).strip() or "dflash2"
        if not re.match(r"^[A-Za-z0-9._-]+$", active):
            raise RuntimeError(f"unsafe active-profile: {active!r}")
        run_cfg = json.loads(remote_exec._ssh_text(
            target, f"cat {remote_exec._remote_path(run_dir + '/qwen4-q4km-' + active + '.json')}",
            timeout=20.0))
        tok_dir = run_cfg["tokenizer"]
        files: dict[str, str] = {
            "serve/frontend.py": remote_exec._remote_path(remote["src_dir"] + "/serve/frontend.py"),
            "serve/qwen4_dialect.py": remote_exec._remote_path(remote["src_dir"] + "/serve/qwen4_dialect.py"),
            "tools/strata_tokenizer.py": remote_exec._remote_path(remote["src_dir"] + "/tools/strata_tokenizer.py"),
        }
        for name in ("vocab.json", "merges.txt", "token_type.json",
                     "chat_template.jinja", "tokenizer.json"):
            files["tokenizer/" + name] = shlex.quote(tok_dir.rstrip("/") + "/" + name)
        for rel, remote_path in files.items():
            data = _ssh_run(target, f"cat {remote_path}", timeout=120.0)
            dest = mirror / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            print(f"synced {rel} ({len(data)} bytes)", flush=True)
        meta = {
            "profile": active,
            "model_name": run_cfg.get("model_name") or config["endpoint"]["model"],
            "tokenizer": tok_dir,
        }
        (mirror / "run-meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Strata local encoder mirror ready: {mirror}", flush=True)
        print("本地依赖提示：pip install jinja2 regex", flush=True)
        return 0
    except (OSError, subprocess.SubprocessError, RuntimeError, ValueError, KeyError) as exc:
        _err(f"sync-encoder failed: {exc}")
        return 1


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:  # noqa: BLE001
            pass
    parser = argparse.ArgumentParser(
        prog="llm-eval-harness",
        description="公共大模型评测脚本（llm-eval/v1；smoke/single/ref440257/concurrency/spec_stats/conformance/quality 已实现）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="本地执行 API 测评，远端仅采集临场显存/内存与部署证据")
    p_run.add_argument("--engine", required=True, help="引擎目录名，如 engine-vllm-rocm")
    p_run.add_argument("--suite", default="smoke", help="套件名（smoke, single, ref440257, concurrency, spec_stats, conformance, quality）")
    p_run.add_argument("--tag", default=None, help="结果标签；默认等于套件名")
    p_run.add_argument("--no-resource-sample", action="store_true",
                       help="跳过远端显存/内存采样（conformance 自动跳过）")
    p_run.add_argument("--ssh-target", default=None, help="user@host；默认读 SSH_TARGET / config 配置")
    p_run.add_argument("--baseline", default=None,
                       help="部署基线名（engine-*/config/baselines/<name>.json）；默认读 baselines/active")
    p_run.set_defaults(func=cmd_run)

    p_local = sub.add_parser("run-local", help="本地进程内直接执行套件（离线测试/内部入口，不在目标机运行）")
    p_local.add_argument("--config", required=True, help="engine eval.json 路径")
    p_local.add_argument("--baseline", default=None,
                         help="可选：覆盖 baselines/active 的部署基线名")
    p_local.add_argument("--suite", required=True, help="套件名")
    p_local.add_argument("--run-id", required=True, help="<engine>/<YYYYMMDD-HHMM>-<tag>")
    p_local.add_argument("--tag", required=True, help="结果标签")
    p_local.add_argument("--out-dir", required=True, help="输出目录（summary.json + requests.jsonl）")
    p_local.set_defaults(func=cmd_run_local)

    p_sync = sub.add_parser("sync-encoder", help="同步 Strata 服务端同款 tokenizer/chat template 到本地镜像目录")
    p_sync.add_argument("--engine", default="engine-strata-rdna3", help="引擎目录名（固定 engine-strata-rdna3）")
    p_sync.add_argument("--ssh-target", default=None, help="user@host；默认读 SSH_TARGET / config 配置")
    p_sync.set_defaults(func=cmd_sync_encoder)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
