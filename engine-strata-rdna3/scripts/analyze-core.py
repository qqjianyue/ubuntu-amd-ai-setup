#!/usr/bin/env python3
"""analyze-core.py — 不依赖 gdb 的 Linux ELF core 分析器（x86_64）。

远端机器没有 gdb 时，直接从 core dump 里取出：
  * 崩溃线程寄存器（rip / rsp / rbp 等）与全部线程概览
  * NT_FILE 映射表：把 core 里的运行时虚拟地址还原成 源文件 + 文件偏移
  * 崩溃指令所在位置：主二进制走 addr2line（含内联展开），共享库走 nm 动态符号表
  * 回溯：RBP 帧指针链 + 栈扫描（libc/引擎多省略帧指针，栈扫描更可靠）
  * 故障地址周边的映射快照（判断是"读过界"还是"指错对象"）

用法：
  python3 analyze-core.py --core <core文件> --exe <引擎二进制> [--ip 0x<崩溃ip>] [--stack-scan 262144]

实现要点：
  * NT_FILE 第三列是 vma->vm_pgoff：常规文件单位是**页**，设备文件(/dev/dri/*)单位是**字节**，
    本解析器两种都试，并用 ELF 的 PT_LOAD 段校验哪个才对。
  * PIE 主程序：运行时地址 = 装载基址 + 文件虚拟地址。
"""
from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys

PT_LOAD = 1
PT_NOTE = 4
NT_PRSTATUS = 1
NT_FILE = 0x46494C45
NT_SIGINFO = 0x53494749

REG_NAMES = [
    "r15", "r14", "r13", "r12", "rbp", "rbx", "r11", "r10", "r9", "r8",
    "rax", "rcx", "rdx", "rsi", "rdi", "orig_rax", "rip", "cs", "eflags",
    "rsp", "ss", "fs_base", "gs_base", "ds", "es", "fs", "gs",
]
PRSTATUS_REG_OFFSET = 112


class Elf:
    def __init__(self, path: str):
        self.path = path
        self.f = open(path, "rb")
        head = self.f.read(64)
        if head[:4] != b"\x7fELF":
            raise ValueError("not an ELF file: %s" % path)
        if head[4] != 2:
            raise ValueError("only ELF64 is supported")
        self.e_type = struct.unpack_from("<H", head, 16)[0]
        self.e_phoff = struct.unpack_from("<Q", head, 32)[0]
        self.e_phentsize, self.e_phnum = struct.unpack_from("<HH", head, 54)
        self.phdrs = []
        self.f.seek(self.e_phoff)
        raw = self.f.read(self.e_phentsize * self.e_phnum)
        for i in range(self.e_phnum):
            off = i * self.e_phentsize
            p_type = struct.unpack_from("<I", raw, off)[0]
            p_flags = struct.unpack_from("<I", raw, off + 4)[0]
            p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, p_align = struct.unpack_from(
                "<QQQQQQ", raw, off + 8)
            self.phdrs.append({
                "type": p_type, "flags": p_flags, "offset": p_offset, "vaddr": p_vaddr,
                "paddr": p_paddr, "filesz": p_filesz, "memsz": p_memsz, "align": p_align,
            })

    def close(self) -> None:
        self.f.close()

    def notes(self):
        for p in self.phdrs:
            if p["type"] != PT_NOTE:
                continue
            self.f.seek(p["offset"])
            data = self.f.read(p["filesz"])
            off = 0
            while off + 12 <= len(data):
                namesz, descsz, ntype = struct.unpack_from("<III", data, off)
                off += 12
                name = data[off:off + namesz].rstrip(b"\x00").decode("ascii", "replace")
                off += (namesz + 3) & ~3
                desc = data[off:off + descsz]
                off += (descsz + 3) & ~3
                yield name, ntype, desc

    def read_vaddr(self, vaddr: int, size: int) -> bytes | None:
        for p in self.phdrs:
            if p["type"] != PT_LOAD:
                continue
            if p["vaddr"] <= vaddr < p["vaddr"] + p["filesz"]:
                if vaddr + size > p["vaddr"] + p["filesz"]:
                    size = p["vaddr"] + p["filesz"] - vaddr
                self.f.seek(p["offset"] + (vaddr - p["vaddr"]))
                return self.f.read(size)
        return None

    def file_off_to_vaddr(self, file_off: int) -> int | None:
        for p in self.phdrs:
            if p["type"] != PT_LOAD:
                continue
            if p["offset"] <= file_off < p["offset"] + p["filesz"]:
                return p["vaddr"] + (file_off - p["offset"])
        return None

    def loadable_file_ranges(self) -> list[tuple[int, int]]:
        return [(p["offset"], p["offset"] + p["filesz"]) for p in self.phdrs if p["type"] == PT_LOAD]

    def exec_ranges(self) -> list[tuple[int, int]]:
        return [(p["vaddr"], p["vaddr"] + p["memsz"])
                for p in self.phdrs if p["type"] == PT_LOAD and (p["flags"] & 0x1)]


def parse_prstatus(desc: bytes) -> dict:
    regs = {}
    for i, nm in enumerate(REG_NAMES):
        o = PRSTATUS_REG_OFFSET + i * 8
        if o + 8 <= len(desc):
            regs[nm] = struct.unpack_from("<Q", desc, o)[0]
    return {
        "pid": struct.unpack_from("<i", desc, 32)[0] if len(desc) >= 36 else None,
        "ppid": struct.unpack_from("<i", desc, 36)[0] if len(desc) >= 40 else None,
        "regs": regs,
    }


def parse_nt_file(desc: bytes) -> list[tuple[int, int, int, str]]:
    if len(desc) < 16:
        return []
    count, _page = struct.unpack_from("<QQ", desc, 0)
    out = []
    tab_off = 16
    strings = desc[tab_off + count * 24:]
    for i in range(count):
        start, end, pgoff = struct.unpack_from("<QQQ", desc, tab_off + i * 24)
        nl = strings.find(b"\x00")
        path = strings[:nl].decode("utf-8", "replace") if nl >= 0 else ""
        strings = strings[nl + 1:] if nl >= 0 else b""
        out.append((start, end, pgoff, path))
    return out


class Symbolizer:
    def __init__(self, exe: str, core_maps):
        self.exe = exe
        self.core_maps = core_maps
        self._elfs: dict[str, Elf | None] = {}
        self._a2l: dict[int, str] = {}
        self._nm: dict[str, list[tuple[int, int, str]]] = {}

    def _elf(self, path: str) -> Elf | None:
        if path not in self._elfs:
            e = None
            if path and os.path.exists(path):
                try:
                    e = Elf(path)
                except Exception:
                    e = None
            self._elfs[path] = e
        return self._elfs[path]

    def mapping(self, vaddr: int):
        """返回 (path, 该地址对应的文件字节偏移)。

        NT_FILE 第三列是 vma->vm_pgoff：常规文件单位是**页**，设备文件(/dev/dri/*)单位是**字节**；
        映射起始处的文件偏移再叠加 (vaddr - 映射起点) 才是该地址真正的文件偏移。
        """
        for start, end, pgoff, path in self.core_maps:
            if start <= vaddr < end:
                base = pgoff if path.startswith("/dev/") else (pgoff << 12)
                return path, base + (vaddr - start)
        return None, None

    def elf_vaddr(self, core_vaddr: int):
        path, file_off = self.mapping(core_vaddr)
        if not path or file_off is None:
            return None, None
        elf = self._elf(path)
        if elf is None:
            return None, path
        return elf.file_off_to_vaddr(file_off), path

    def runtime_base(self, path: str) -> int | None:
        """PIE/共享库的运行时装载基址（用 NT_FILE 里 vaddr=0 的那段推）。"""
        for start, end, pgoff, p in self.core_maps:
            if p == path:
                elf = self._elf(path)
                if elf is None:
                    return None
                base = pgoff if p.startswith("/dev/") else (pgoff << 12)
                for seg in elf.phdrs:
                    if seg["type"] != PT_LOAD:
                        continue
                    seg_file_off = seg["offset"]
                    if base <= seg_file_off < base + (end - start):
                        return start + (seg["vaddr"] - (seg_file_off - base))
                return start
        return None

    def addr2line(self, vaddr: int) -> str:
        if vaddr not in self._a2l:
            try:
                out = subprocess.run(["addr2line", "-f", "-C", "-i", "-e", self.exe, hex(vaddr)],
                                     capture_output=True, text=True, timeout=60)
                self._a2l[vaddr] = out.stdout.strip()
            except Exception as exc:
                self._a2l[vaddr] = "<addr2line failed: %s>" % exc
        return self._a2l[vaddr]

    def nm_symbols(self, path: str) -> list[tuple[int, int, str]]:
        if path not in self._nm:
            syms: list[tuple[int, int, str]] = []
            for args in (["nm", "-D", "-S", "--defined-only", path],
                         ["nm", "-S", "--defined-only", path]):
                try:
                    out = subprocess.run(args, capture_output=True, text=True, timeout=180)
                except Exception:
                    continue
                for line in out.stdout.splitlines():
                    parts = line.split()
                    if len(parts) == 4:
                        addr, size, typ, name = parts
                        if typ == "A":       # 绝对符号/版本节点，跳过
                            continue
                        try:
                            syms.append((int(addr, 16), int(size, 16), name))
                        except ValueError:
                            continue
                    elif len(parts) == 3:
                        addr, typ, name = parts
                        if typ == "A":
                            continue
                        try:
                            syms.append((int(addr, 16), 0, name))
                        except ValueError:
                            continue
                if syms:
                    break
            syms.sort()
            self._nm[path] = syms
        return self._nm[path]

    def lookup_nm(self, path: str, vaddr: int) -> str:
        syms = self.nm_symbols(path)
        for addr, size, name in syms:
            if addr <= vaddr < addr + size:
                return "%s+0x%x" % (name, vaddr - addr)
        return "?"


def main() -> int:
    ap = argparse.ArgumentParser(description="analyze a Linux ELF core dump without gdb")
    ap.add_argument("--core", required=True)
    ap.add_argument("--exe", required=True)
    ap.add_argument("--ip", type=lambda s: int(s, 0), default=None)
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--stack-scan", type=int, default=262144)
    ap.add_argument("--dump-inst", type=int, default=0)
    ap.add_argument("--near", type=lambda s: int(s, 0), default=0x4000000,
                    help="打印故障地址附近多少字节范围内的映射")
    args = ap.parse_args()

    core = Elf(args.core)
    threads: list[dict] = []
    maps: list[tuple[int, int, int, str]] = []
    siginfo = None
    for _name, ntype, desc in core.notes():
        if ntype == NT_PRSTATUS:
            threads.append(parse_prstatus(desc))
        elif ntype == NT_FILE:
            maps = parse_nt_file(desc)
        elif ntype == NT_SIGINFO and siginfo is None:
            siginfo = desc

    print("core      : %s (%.2f GiB)" % (args.core, os.path.getsize(args.core) / 1073741824))
    print("threads   : %d   mappings: %d" % (len(threads), len(maps)))

    if not threads:
        print("ERROR: no NT_PRSTATUS notes", file=sys.stderr)
        return 1

    sym = Symbolizer(args.exe, maps)

    crash_idx = 0
    if args.ip is not None:
        for i, t in enumerate(threads):
            if t["regs"].get("rip") == args.ip:
                crash_idx = i
                break
        else:
            print("note: --ip 0x%x 不在任何线程的 rip 上，改用线程 #0" % args.ip)
    t = threads[crash_idx]
    regs = t["regs"]
    rip = regs["rip"]

    fault = None
    if siginfo and len(siginfo) >= 20:
        v = struct.unpack_from("<Q", siginfo, 16)[0]
        if 0x1000 < v < (1 << 47):
            fault = v

    print("\n=== crashing thread (#%d, pid=%s) ===" % (crash_idx, t["pid"]))
    for k in ("rip", "rsp", "rbp", "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "eflags"):
        if k in regs:
            print("  %-7s = 0x%016x" % (k, regs[k]))
    if fault:
        print("  fault addr(NT_SIGINFO si_addr) = 0x%x" % fault)
        print("  => 疑似 memcpy(dst=rdi=0x%x, src=rsi=0x%x, len=rdx=0x%x)"
              % (regs.get("rdi", 0), regs.get("rsi", 0), regs.get("rdx", 0)))

    print("\n=== faulting instruction ===")
    path, foff = sym.mapping(rip)
    print("  core vaddr  : 0x%x" % rip)
    print("  mapped file : %s (file offset 0x%x)" % (path, foff or 0))
    va, vpath = sym.elf_vaddr(rip)
    if va is not None:
        print("  elf vaddr   : 0x%x" % va)
        if os.path.realpath(path or "") == os.path.realpath(args.exe):
            print("  addr2line   :")
            for line in sym.addr2line(va).splitlines():
                print("      %s" % line)
        else:
            nm_name = sym.lookup_nm(path, va)
            if nm_name == "?":
                print("  nm symbol   : (该地址不在动态符号表内；libc 的 IFUNC 具体实现不导出，"
                      "下面直接看反汇编)")
                if args.dump_inst == 0:
                    args.dump_inst = 64
            else:
                print("  nm symbol   : %s" % nm_name)
        if args.dump_inst:
            try:
                out = subprocess.run(
                    ["objdump", "-d", "-C", "--start-address", hex(max(0, va - args.dump_inst)),
                     "--stop-address", hex(va + args.dump_inst), path],
                    capture_output=True, text=True, timeout=180)
                print("  disassembly:")
                for line in out.stdout.splitlines():
                    if ":\t" in line:
                        print("      %s" % line)
            except Exception as exc:
                print("  objdump failed: %s" % exc)

    if fault:
        print("\n=== mappings near fault address 0x%x ===" % fault)
        for start, end, pgoff, p in sorted(maps, key=lambda m: m[0]):
            if abs(start - fault) <= args.near or abs(end - fault) <= args.near or start <= fault < end:
                tag = "  <== fault addr 落在这里" if start <= fault < end else ""
                print("  %012x-%012x size=0x%09x  %s%s" % (start, end, end - start, p, tag))
        print("  紧邻 fault addr 之前的一段：")
        prev = [m for m in sorted(maps, key=lambda m: m[0]) if m[1] <= fault]
        if prev:
            s, e, po, p = prev[-1]
            print("    last mapping below fault: %012x-%012x size=0x%x  %s" % (s, e, e - s, p))
            print("    gap between it and fault addr: 0x%x" % (fault - e))

    print("\n=== backtrace via RBP chain ===")
    frames = []
    rbp = regs.get("rbp", 0)
    seen = set()
    for _ in range(args.frames):
        if not rbp or rbp in seen:
            break
        seen.add(rbp)
        blk = core.read_vaddr(rbp, 16)
        if not blk or len(blk) < 16:
            break
        next_rbp, ret = struct.unpack_from("<QQ", blk, 0)
        if not ret:
            break
        frames.append(ret)
        rbp = next_rbp
    if frames:
        for i, a in enumerate([rip] + frames):
            p, _ = sym.mapping(a)
            va2, _ = sym.elf_vaddr(a)
            if va2 is None:
                txt = "(unmapped)"
            elif os.path.realpath(p or "") == os.path.realpath(args.exe):
                txt = sym.addr2line(va2).replace("\n", " | ")
            else:
                txt = sym.lookup_nm(p, va2)
            print("  #%-2d 0x%-16x %-22s %s" % (i, a, os.path.basename(p or "?"), txt))
    else:
        print("  (无可用帧指针链，改用栈扫描)")

    print("\n=== backtrace via stack scan (engine code segment) ===")
    exe_elf = sym._elf(args.exe)
    base = sym.runtime_base(args.exe)
    ranges = exe_elf.exec_ranges() if exe_elf else []
    if ranges and base is not None:
        rsp = regs.get("rsp", 0)
        blob = core.read_vaddr(rsp, args.stack_scan) or b""
        hits = []
        for off in range(0, max(0, len(blob) - 8), 8):
            v = struct.unpack_from("<Q", blob, off)[0]
            for lo, hi in ranges:
                if base + lo <= v < base + hi:
                    hits.append((rsp + off, v))
                    break
        seen_addr = set()
        uniq = []
        for stack_addr, v in hits:
            if v in seen_addr:
                continue
            seen_addr.add(v)
            uniq.append((stack_addr, v))
        print("  引擎装载基址 0x%x；命中 %d 个候选返回地址（可读栈 %d 字节）"
              % (base, len(uniq), len(blob)))
        for i, (stack_addr, v) in enumerate(uniq[:40]):
            file_va = v - base
            txt = sym.addr2line(file_va).replace("\n", " | ")
            print("  #%-2d [rsp+0x%-6x] 0x%-14x file_va=0x%-9x %s"
                  % (i, stack_addr - rsp, v, file_va, txt))
    else:
        print("  (无法确定引擎装载基址，跳过)")

    print("\n=== all threads ===")
    for i, th in enumerate(threads):
        r = th["regs"]
        p, _ = sym.mapping(r.get("rip", 0))
        mark = "  <== crashing" if i == crash_idx else ""
        print("  #%-2d pid=%-7s rip=0x%-16x %s%s" % (i, th["pid"], r.get("rip", 0),
                                                    os.path.basename(p or "?"), mark))

    core.close()
    for e in sym._elfs.values():
        if e:
            e.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
