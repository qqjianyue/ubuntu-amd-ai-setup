"""Post-deployment probe: startup arguments / VRAM / memory evidence for the smoke
``deployment_probe`` check (SPEC §6.1).

Collection口径参考 engine-llamaccp-avalon/scripts/collect-usage.sh（进程发现与启动参数、
sysfs 显存三项、进程独占 VRAM 的 fdinfo、meminfo、/proc/<pid>/status、smaps_rollup、
smaps 按映射聚合），只保留三引擎通用的核心项；引擎专属项（[mem] 记账、/slots、日志）
不在本模块范围。

安全约定：结果不存响应正文与密钥。cmdline 记录前必须经 redact_args() 脱敏
（敏感 flag 值打码 + 长 hex 串兜底）。本模块只做读取，不发起任何 HTTP 请求。

root 可注入：默认读本机真实 /proc 与 /sys（harness 经 SSH 在评测主机上运行，读到的
就是服务所在机器）；单测注入临时目录假树。
"""
from __future__ import annotations

import os
import re

__all__ = [
    "collect", "find_pids", "read_cmdline", "redact_args", "read_vram_cards",
    "read_process_vram", "read_meminfo", "read_proc_status", "read_smaps_rollup",
    "read_smaps_top",
]

# 敏感 flag（精确匹配；--api-key-file 这类路径 flag 不在其列，不打码）。
SENSITIVE_FLAGS = frozenset({
    "api-key", "api_key", "apikey", "token", "secret", "password", "credential",
})

# 兜底：独立成项的超长 hex 串（如内联 key 值）一律打码。
_HEX_RE = re.compile(r"^[0-9a-fA-F]{24,}$")

_SMAPS_HDR_RE = re.compile(r"^([0-9a-f]+)-([0-9a-f]+) (\S+) \S+ \S+ \S+\s*(.*)$")
_SMAPS_KB_RE = re.compile(r"^(Rss|Pss|Locked|Swap):\s+(\d+) kB")

# /proc/meminfo 显式键映射（值单位 kB → 字节）。
MEMINFO_KEYS = {
    "MemTotal": "mem_total_bytes",
    "MemFree": "mem_free_bytes",
    "MemAvailable": "mem_available_bytes",
    "Buffers": "buffers_bytes",
    "Cached": "cached_bytes",
    "SwapTotal": "swap_total_bytes",
    "SwapFree": "swap_free_bytes",
}

# /proc/<pid>/status 键映射（collect-usage.sh 同款 9 键；Threads 为计数无单位）。
STATUS_KEYS = {
    "VmRSS": "vm_rss_bytes",
    "VmSwap": "vm_swap_bytes",
    "VmSize": "vm_size_bytes",
    "VmPeak": "vm_peak_bytes",
    "RssAnon": "rss_anon_bytes",
    "RssFile": "rss_file_bytes",
    "RssShmem": "rss_shmem_bytes",
    "Mlocked": "mlocked_bytes",
}

# /proc/<pid>/smaps_rollup 键映射（collect-usage.sh 同款 9 键，单位 kB）。
ROLLUP_KEYS = {
    "Rss": "rss_bytes",
    "Pss": "pss_bytes",
    "Private_Clean": "private_clean_bytes",
    "Private_Dirty": "private_dirty_bytes",
    "Shared_Clean": "shared_clean_bytes",
    "Shared_Dirty": "shared_dirty_bytes",
    "Anonymous": "anonymous_bytes",
    "Locked": "locked_bytes",
    "Swap": "swap_bytes",
}

# fdinfo 显存三项（amdgpu；实测单位 KiB，统一换算为字节）。
_FDINFO_VRAM = (
    ("drm-total-vram", "total"),
    ("drm-shared-vram", "shared"),
    ("drm-resident-vram", "resident"),
)


def _read_int_file(path: str) -> int | None:
    try:
        with open(path, "r", encoding="ascii", errors="replace") as fh:
            text = fh.read().strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else None


def _read_kb_field(path: str, key_map: dict[str, str]) -> dict:
    """逐行读 ``Key: 123 kB`` 形态文件，按 key_map 显式映射为字节字段。读不到返回 {}。"""
    out: dict = {}
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                key, _, rest = line.partition(":")
                field = key_map.get(key.strip())
                if field is None:
                    continue
                parts = rest.split()
                if parts and parts[0].isdigit():
                    out[field] = int(parts[0]) * 1024
    except OSError:
        return {}
    return out


def find_pids(pattern: str, root: str = "/") -> list[int]:
    """扫 root/proc/<pid>/cmdline，做字节级子串匹配（同 pgrep -f 语义）。

    返回排序后的 pid 列表；排除自身进程（避免探测参数恰好匹配到 harness 自己）。
    root/proc 不存在（如 Windows 本机）时返回空列表。
    """
    proc = os.path.join(root, "proc")
    pat = pattern.encode("utf-8")
    found: list[int] = []
    try:
        entries = os.listdir(proc)
    except OSError:
        return found
    self_pid = os.getpid()
    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        if pid == self_pid:
            continue
        try:
            with open(os.path.join(proc, name, "cmdline"), "rb") as fh:
                data = fh.read()
        except OSError:
            continue
        if pat in data:
            found.append(pid)
    return sorted(found)


def read_cmdline(pid: int, root: str = "/") -> list[str] | None:
    """读 /proc/<pid>/cmdline 为参数列表（未脱敏！记录前必须过 redact_args）。"""
    try:
        with open(os.path.join(root, "proc", str(pid), "cmdline"), "rb") as fh:
            data = fh.read()
    except OSError:
        return None
    args = [a.decode("utf-8", "replace") for a in data.split(b"\x00") if a]
    return args or None


def redact_args(args: list[str]) -> list[str]:
    """脱敏启动参数：敏感 flag 的值打码（``--flag value`` 与 ``--flag=value`` 两形），
    另对独立成项的 ≥24 位 hex 串兜底打码。``--api-key-file <路径>`` 不在敏感集内，保留。
    """
    out: list[str] = []
    mask_next = False
    for tok in args:
        if mask_next:
            out.append("***")
            mask_next = False
            continue
        flag_part = tok.split("=", 1)[0] if tok.startswith("-") else tok
        stripped = flag_part.lstrip("-")
        if tok.startswith("-") and stripped in SENSITIVE_FLAGS:
            if "=" in tok:
                flag, _, _value = tok.partition("=")
                out.append(flag + "=***")
            else:
                out.append(tok)
                mask_next = True
            continue
        out.append("***hex***" if _HEX_RE.match(tok) else tok)
    return out


def read_vram_cards(root: str = "/") -> dict:
    """各 DRM 计算卡的 sysfs 显存三项（collect-usage.sh 同款口径：跳过 cardN-M 连接器节点）。

    只收录 used/total 均可读的卡；gtt 读不到为 None。返回 {卡名: {used_bytes, total_bytes, gtt_used_bytes}}。
    """
    drm = os.path.join(root, "sys", "class", "drm")
    cards: dict = {}
    try:
        names = sorted(os.listdir(drm))
    except OSError:
        return cards
    for name in names:
        if "-" in name:  # card0-DP-1 等连接器节点，非计算卡
            continue
        dev = os.path.join(drm, name, "device")
        total = _read_int_file(os.path.join(dev, "mem_info_vram_total"))
        used = _read_int_file(os.path.join(dev, "mem_info_vram_used"))
        if total is None or used is None:
            continue
        cards[name] = {
            "used_bytes": used,
            "total_bytes": total,
            "gtt_used_bytes": _read_int_file(os.path.join(dev, "mem_info_gtt_used")),
        }
    return cards


def _parse_fdinfo_vram(path: str) -> dict:
    """解析 fdinfo 的 drm-*-vram 行（形态 ``drm-total-vram:\\t48680268 KiB``，实测单位 KiB）。"""
    out: dict = {}
    try:
        with open(path, "r", encoding="ascii", errors="replace") as fh:
            for line in fh:
                for src, dst in _FDINFO_VRAM:
                    if line.startswith(src + ":"):
                        m = re.match(re.escape(src) + r":\s*(\d+)", line)
                        if m:
                            out[dst] = int(m.group(1)) * 1024
    except OSError:
        pass
    return out


def read_process_vram(pid: int, root: str = "/") -> dict | None:
    """进程独占 VRAM：扫 /proc/<pid>/fd 的 renderD 符号链接，读对应 fdinfo 显存项。

    fdinfo 单位 KiB（2026-12-25 远端实测：``drm-total-vram: 48680268 KiB``），统一换算为字节。
    同一设备多个 fd 的读数重复，取最大值。无 renderD fd 或目录不可读返回 None
    （权限不足时 fd_count 仍计入、三项为 None，属可降级证据）。
    """
    fd_dir = os.path.join(root, "proc", str(pid), "fd")
    try:
        fds = sorted(os.listdir(fd_dir))
    except OSError:
        return None
    best = {"total": None, "shared": None, "resident": None}
    count = 0
    for name in fds:
        try:
            target = os.readlink(os.path.join(fd_dir, name))
        except OSError:
            continue
        if "renderD" not in target:
            continue
        count += 1
        info = _parse_fdinfo_vram(os.path.join(root, "proc", str(pid), "fdinfo", name))
        for key in best:
            val = info.get(key)
            if val is not None and (best[key] is None or val > best[key]):
                best[key] = val
    if count == 0:
        return None
    return {
        "fd_count": count,
        "total_vram_bytes": best["total"],
        "shared_vram_bytes": best["shared"],
        "resident_vram_bytes": best["resident"],
    }


def read_meminfo(root: str = "/") -> dict:
    """root/proc/meminfo 的显式键映射（kB → 字节）；读不到返回 {}。"""
    return _read_kb_field(os.path.join(root, "proc", "meminfo"), MEMINFO_KEYS)


def read_proc_status(pid: int, root: str = "/") -> dict:
    """/proc/<pid>/status 的 9 键（collect-usage.sh 同款；kB → 字节，Threads 为计数）。"""
    path = os.path.join(root, "proc", str(pid), "status")
    out = _read_kb_field(path, STATUS_KEYS)
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("Threads:"):
                    parts = line.partition(":")[2].split()
                    if parts and parts[0].isdigit():
                        out["threads"] = int(parts[0])
                    break
    except OSError:
        pass
    return out


def read_smaps_rollup(pid: int, root: str = "/") -> dict:
    """/proc/<pid>/smaps_rollup 的 9 键（collect-usage.sh 同款；kB → 字节）。"""
    return _read_kb_field(os.path.join(root, "proc", str(pid), "smaps_rollup"), ROLLUP_KEYS)


def read_smaps_top(pid: int, root: str = "/", limit: int = 12) -> list[dict]:
    """smaps 按映射聚合（分组口径与 collect-usage.sh 一致：FILE <basename 26 字符> /
    [anon] / 其它路径前 30 字符），按 rss 降序取前 limit 项。读不到返回 []。
    """
    path = os.path.join(root, "proc", str(pid), "smaps")
    groups: dict[str, dict] = {}
    cur: dict | None = None
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                m = _SMAPS_HDR_RE.match(line)
                if m:
                    lo, hi = int(m.group(1), 16), int(m.group(2), 16)
                    p = m.group(4).strip() or "[anon]"
                    if p.startswith("/"):
                        key = "FILE " + p.split("/")[-1][:26]
                    elif p == "[anon]":
                        key = "[anon]"
                    else:
                        key = p[:30]
                    cur = groups.setdefault(key, {
                        "size_bytes": 0, "rss_bytes": 0, "locked_bytes": 0, "swap_bytes": 0,
                    })
                    cur["size_bytes"] += hi - lo
                    continue
                m2 = _SMAPS_KB_RE.match(line)
                if m2 and cur is not None:
                    kb = int(m2.group(2)) * 1024
                    name = m2.group(1)
                    if name == "Rss":
                        cur["rss_bytes"] += kb
                    elif name == "Locked":
                        cur["locked_bytes"] += kb
                    elif name == "Swap":
                        cur["swap_bytes"] += kb
    except OSError:
        return []
    top = sorted(groups.items(), key=lambda kv: -kv[1]["rss_bytes"])[:limit]
    return [dict(mapping=key, **values) for key, values in top]


def collect(pattern: str, root: str = "/") -> dict:
    """采集部署探测证据。返回的 dict 键全集固定（值可为 None/空），errors 为人类可读
    的缺失原因（权限/不存在等降级说明），不抛异常。
    """
    errors: list[str] = []
    pids = find_pids(pattern, root)
    evidence: dict = {
        "pattern": pattern,
        "found_pids": pids,
        "pid": pids[0] if pids else None,
        "cmdline": None,
        "vram_cards": read_vram_cards(root),
        "process_vram": None,
        "meminfo": read_meminfo(root),
        "process_status": None,
        "smaps_rollup": None,
        "smaps_top": [],
        "errors": errors,
    }
    if not pids:
        errors.append(f"no process matching {pattern!r} found in /proc")
        if not evidence["vram_cards"]:
            errors.append("no DRM card with readable mem_info_vram_total/used")
        if "mem_available_bytes" not in evidence["meminfo"]:
            errors.append("cannot read MemAvailable from meminfo")
        return evidence

    pid = pids[0]
    args = read_cmdline(pid, root)
    if args is None:
        errors.append(f"cannot read /proc/{pid}/cmdline")
    else:
        evidence["cmdline"] = redact_args(args)

    evidence["process_vram"] = read_process_vram(pid, root)
    if evidence["process_vram"] is None:
        errors.append(f"no readable renderD fd for /proc/{pid} (process VRAM unknown)")

    status = read_proc_status(pid, root)
    if status:
        evidence["process_status"] = status
    else:
        errors.append(f"cannot read /proc/{pid}/status (permission?)")

    rollup = read_smaps_rollup(pid, root)
    if rollup:
        evidence["smaps_rollup"] = rollup
    else:
        errors.append(f"cannot read /proc/{pid}/smaps_rollup (permission?)")

    top = read_smaps_top(pid, root)
    if top:
        evidence["smaps_top"] = top
    else:
        errors.append(f"cannot read /proc/{pid}/smaps (permission?)")

    if not evidence["vram_cards"]:
        errors.append("no DRM card with readable mem_info_vram_total/used")
    if "mem_available_bytes" not in evidence["meminfo"]:
        errors.append("cannot read MemAvailable from meminfo")
    return evidence
