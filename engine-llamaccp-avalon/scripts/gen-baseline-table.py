#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从 engine-llamaccp-avalon/BASELINE.md 的「2. 基准对照表」生成可交互的单文件 HTML 表格。

用法（在任意目录执行均可）：
    python engine-llamaccp-avalon/scripts/gen-baseline-table.py
    python engine-llamaccp-avalon/scripts/gen-baseline-table.py --src engine-llamaccp-avalon/BASELINE.md --out engine-llamaccp-avalon/benchmarks/baseline-table.html

设计要点：
  * BASELINE.md 的 Markdown 表格是唯一数据源（single source of truth），
    本脚本只做「读取 → 渲染」，不存第二份数据，避免两边漂移。
  * 输出为完全自包含的单个 .html（无外链字体 / 无 CDN），双击即可离线打开。
  * 交互：全文搜索（高亮）、按「类别」筛选、按基准列（A~H）显隐、行计数、重置。
"""
from __future__ import annotations

import argparse
import html
import json
import posixpath
import re
import sys
from pathlib import Path

# ---------------------------------------------------------------- markdown 解析

SECTION2_RE = re.compile(r"^##\s*2\.\s*基准对照表")
NEXT_H2_RE = re.compile(r"^##\s")


def extract_table(md_lines: list[str]) -> tuple[list[str], list[list[str]]]:
    """定位「## 2. 基准对照表」小节里的第一张 Markdown 表格，返回 (表头, 数据行)。"""
    start = None
    for i, line in enumerate(md_lines):
        if SECTION2_RE.match(line):
            start = i + 1
            break
    if start is None:
        raise SystemExit("未找到「## 2. 基准对照表」小节")

    table_lines: list[str] = []
    for line in md_lines[start:]:
        if NEXT_H2_RE.match(line):
            break
        if line.lstrip().startswith("|"):
            table_lines.append(line.strip())
        elif table_lines:
            # 表格后的空行：表格结束
            break

    table_lines = [l for l in table_lines if not re.fullmatch(r"\|[\s:|-]+\|", l)]
    if len(table_lines) < 2:
        raise SystemExit("小节内未解析到表格")

    def split_row(line: str) -> list[str]:
        return [c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]]

    header = split_row(table_lines[0])
    rows = [split_row(l) for l in table_lines[1:]]
    for r in rows:
        if len(r) != len(header):
            raise SystemExit(f"列数不一致：表头 {len(header)} 列，数据行 {len(r)} 列 → {r[:2]}")
    return header, rows


def md_inline_to_html(s: str, link_prefix: str = "") -> str:
    """把表格单元格里的常见 Markdown 行内语法转成 HTML（先转义，再替换）。

    link_prefix：Markdown 里的相对链接以 engine-llamaccp-avalon/ 为基准，而 HTML 位于 engine-llamaccp-avalon/benchmarks/，
    因此需要把相对链接重写为相对输出文件的路径（如 benchmarks/x.md → x.md）。
    """
    s = html.escape(s, quote=False)
    # 行内代码（先占位，避免内部内容被后续规则改写）
    code_spans: list[str] = []

    def _code(m: re.Match) -> str:
        code_spans.append(m.group(1))
        return f"\x00{len(code_spans) - 1}\x00"

    s = re.sub(r"`([^`]+)`", _code, s)
    # 链接 [text](url)
    def _link(m: re.Match) -> str:
        text, href = m.group(1), m.group(2)
        if not re.match(r"^(?:[a-z]+:|#|/)", href, re.I):
            href = posixpath.normpath(link_prefix + href)
        return f'<a href="{href}" target="_blank" rel="noopener">{text}</a>'

    s = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", _link, s)
    # 粗体 **x**
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    # 转义过的竖线
    s = s.replace("\\|", "|")

    def _restore(m: re.Match) -> str:
        return f"<code>{code_spans[int(m.group(1))]}</code>"

    s = re.sub(r"\x00(\d+)\x00", _restore, s)
    return s


def md_inline_to_text(s: str) -> str:
    """纯文本版本（用于搜索与高亮）。"""
    s = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", r"\1", s)
    s = s.replace("**", "").replace("`", "").replace("\\|", "|")
    return s


# ---------------------------------------------------------------- HTML 模板

TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>基准对照表 · Qwen4-35B-A3B（A~H 八档）</title>
<style>
  :root{
    --bg:#fafafa; --card:#ffffff; --line:#e4e4e7; --line-soft:#f1f1f3;
    --ink:#18181b; --ink-2:#3f3f46; --muted:#71717a; --faint:#a1a1aa;
    --accent:#f59e0b; --accent-soft:rgba(245,158,11,.10); --accent-line:rgba(245,158,11,.38);
    --crit:#e11d48; --crit-soft:rgba(225,29,72,.07);
    --ok:#059669; --ok-soft:rgba(5,150,105,.08);
    --f7:#f59e0b; --f7g:#7c3aed;
    --shadow:0 2px 8px rgba(0,0,0,.05);
    --mono:ui-monospace,"Cascadia Mono","JetBrains Mono",Consolas,"Courier New",monospace;
    --sans:system-ui,-apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
  }
  @media (prefers-color-scheme: dark){
    :root{
      --bg:#151517; --card:#1c1c1f; --line:#2c2c31; --line-soft:#242428;
      --ink:#f2f2f3; --ink-2:#d4d4d8; --muted:#9d9da6; --faint:#6f6f79;
      --accent:#fbbf24; --accent-soft:rgba(251,191,36,.12); --accent-line:rgba(251,191,36,.40);
      --crit:#fb7185; --crit-soft:rgba(251,113,133,.12);
      --ok:#34d399; --ok-soft:rgba(52,211,153,.12);
      --f7:#fbbf24; --f7g:#a78bfa;
      --shadow:0 2px 10px rgba(0,0,0,.35);
    }
  }
  *{box-sizing:border-box}
  html,body{margin:0;padding:0}
  body{
    background:var(--bg); color:var(--ink); font-family:var(--sans);
    font-size:14px; line-height:1.55; -webkit-font-smoothing:antialiased;
  }
  a{color:#b45309}
  @media (prefers-color-scheme: dark){ a{color:var(--accent)} }

  header{
    padding:26px 24px 14px; max-width:1800px; margin:0 auto;
  }
  .eyebrow{font-size:11.5px;letter-spacing:.16em;text-transform:uppercase;color:var(--accent);font-weight:700}
  h1{font-size:24px;font-weight:650;letter-spacing:-.01em;margin:6px 0 4px}
  .sub{color:var(--muted);font-size:13px;margin:0}
  .sub code{font-family:var(--mono);font-size:12px;background:var(--line-soft);padding:1px 5px;border-radius:4px}

  /* ---------- 工具栏（吸顶） ---------- */
  .toolbar{
    position:sticky; top:0; z-index:30;
    background:color-mix(in srgb, var(--bg) 88%, transparent);
    backdrop-filter:blur(10px); -webkit-backdrop-filter:blur(10px);
    border-bottom:1px solid var(--line);
  }
  .toolbar-inner{max-width:1800px;margin:0 auto;padding:12px 24px 10px;display:flex;flex-direction:column;gap:10px}
  .row1{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
  .search{position:relative;flex:1 1 320px;min-width:220px}
  .search svg{position:absolute;left:11px;top:50%;transform:translateY(-50%);width:15px;height:15px;color:var(--faint)}
  .search input{
    width:100%; padding:8px 34px 8px 32px; font:inherit; font-size:13.5px;
    color:var(--ink); background:var(--card); border:1px solid var(--line);
    border-radius:9px; outline:none; transition:border-color .15s, box-shadow .15s;
  }
  .search input:focus{border-color:var(--accent);box-shadow:0 0 0 3px var(--accent-soft)}
  .search .clear{
    position:absolute;right:6px;top:50%;transform:translateY(-50%);
    border:0;background:transparent;color:var(--faint);cursor:pointer;
    font-size:16px;line-height:1;padding:3px 5px;border-radius:5px;display:none;
  }
  .search .clear:hover{color:var(--ink);background:var(--line-soft)}
  .search.has-value .clear{display:block}
  .count{font-size:12.5px;color:var(--muted);white-space:nowrap;font-variant-numeric:tabular-nums}
  .count b{color:var(--ink);font-weight:650}
  .btn{
    font:inherit;font-size:12.5px;padding:6px 11px;border-radius:8px;cursor:pointer;
    border:1px solid var(--line);background:var(--card);color:var(--ink-2);
    transition:background .12s,border-color .12s,color .12s;
  }
  .btn:hover{border-color:var(--accent-line);color:var(--ink)}
  .btn:focus-visible{outline:2px solid var(--accent);outline-offset:2px}

  .filters{display:flex;gap:18px;flex-wrap:wrap;align-items:center}
  .fgroup{display:flex;gap:6px;align-items:center;flex-wrap:wrap}
  .flabel{font-size:11.5px;font-weight:650;letter-spacing:.05em;color:var(--faint);margin-right:2px}
  .chip{
    font:inherit;font-size:12.5px;padding:4px 10px;border-radius:999px;cursor:pointer;
    border:1px solid var(--line);background:var(--card);color:var(--ink-2);
    display:inline-flex;align-items:center;gap:5px;transition:all .12s;
  }
  .chip .n{font-size:11px;color:var(--faint);font-variant-numeric:tabular-nums}
  .chip:hover{border-color:var(--accent-line)}
  .chip[aria-pressed="true"]{
    background:var(--accent-soft);border-color:var(--accent-line);color:var(--ink);font-weight:600;
  }
  .chip[aria-pressed="true"] .n{color:var(--accent)}
  .colchip{font-family:var(--mono);font-size:12px;padding:4px 9px;border-radius:8px}
  .colchip[aria-pressed="false"]{opacity:.42;text-decoration:line-through}
  .colchip.f7[aria-pressed="true"]{background:var(--accent-soft);border-color:var(--accent-line)}
  .colchip.fg[aria-pressed="true"]{background:rgba(124,58,237,.10);border-color:rgba(124,58,237,.4)}
  @media (prefers-color-scheme: dark){ .colchip.fg[aria-pressed="true"]{background:rgba(167,139,250,.14)} }
  .colchip.fh[aria-pressed="true"]{background:rgba(5,150,105,.10);border-color:rgba(5,150,105,.4)}
  @media (prefers-color-scheme: dark){ .colchip.fh[aria-pressed="true"]{background:rgba(52,211,153,.14)} }

  /* ---------- 表格 ---------- */
  .table-wrap{
    max-width:1800px;margin:18px auto 60px;padding:0 24px;
  }
  .table-card{
    background:var(--card);border:1px solid var(--line);border-radius:14px;
    box-shadow:var(--shadow);overflow:hidden;
  }
  .scroll{overflow:auto;max-height:calc(100vh - 170px)}
  table{border-collapse:separate;border-spacing:0;width:100%;min-width:1100px;font-size:13px}
  thead th{
    position:sticky;top:0;z-index:3;background:var(--card);
    border-bottom:1px solid var(--line);padding:10px 12px;text-align:left;
    font-weight:650;font-size:12.5px;color:var(--ink);white-space:nowrap;
  }
  thead th .thsub{display:block;font-weight:400;font-size:11.5px;color:var(--faint);margin-top:2px}
  thead th.f7{background:linear-gradient(180deg,var(--accent-soft),transparent 85%)}
  thead th.fg{background:linear-gradient(180deg,rgba(124,58,237,.09),transparent 85%)}
  @media (prefers-color-scheme: dark){ thead th.fg{background:linear-gradient(180deg,rgba(167,139,250,.12),transparent 85%)} }
  thead th.fh{background:linear-gradient(180deg,rgba(5,150,105,.09),transparent 85%)}
  @media (prefers-color-scheme: dark){ thead th.fh{background:linear-gradient(180deg,rgba(52,211,153,.12),transparent 85%)} }

  tbody td{
    padding:9px 12px;border-bottom:1px solid var(--line-soft);vertical-align:top;
    color:var(--ink-2);overflow-wrap:anywhere;
  }
  tbody tr:last-child td{border-bottom:0}
  tbody tr:hover td{background:color-mix(in srgb, var(--accent) 4%, transparent)}
  tbody td strong{color:var(--ink);font-weight:650}
  tbody td code{
    font-family:var(--mono);font-size:11.5px;background:var(--line-soft);
    padding:1px 4px;border-radius:4px;color:var(--ink-2);
  }
  td.bench{min-width:150px;max-width:260px;font-variant-numeric:tabular-nums}
  td.f7{background:color-mix(in srgb, var(--accent) 5%, transparent)}
  tbody tr:hover td.f7{background:color-mix(in srgb, var(--accent) 9%, transparent)}
  tbody td.f7 strong{font-weight:700}
  td.cat{white-space:nowrap;font-size:12px;font-weight:600;color:var(--ink-2)}
  .cat-badge{
    display:inline-block;padding:2px 8px;border-radius:999px;font-size:11.5px;
    background:var(--line-soft);border:1px solid var(--line);color:var(--ink-2);
  }
  td.note{min-width:260px;max-width:440px;font-size:12.5px;color:var(--muted)}
  td.note strong{color:var(--ink-2)}
  td.muted{color:var(--faint)}

  /* 单元格语义着色 */
  .hit search, mark{background:var(--accent-soft);color:inherit;border-radius:3px;padding:0 2px;box-shadow:0 0 0 1px var(--accent-line)}
  .cell-ok{color:var(--ok)}
  .cell-crit{color:var(--crit)}
  td.bench.unmeasured{color:var(--faint);font-style:italic}
  td.bench.critcol{background:var(--crit-soft)}

  .empty{padding:44px 20px;text-align:center;color:var(--muted)}
  .empty b{color:var(--ink)}
  .empty .btn{margin-top:10px}

  footer{max-width:1800px;margin:0 auto;padding:0 24px 40px;color:var(--faint);font-size:12px}
  footer code{font-family:var(--mono)}
  @media (max-width:720px){
    header{padding:18px 14px 10px}
    .toolbar-inner{padding:10px 14px 8px}
    .table-wrap{padding:0 14px}
    h1{font-size:19px}
  }
  @media print{
    .toolbar{display:none}
    .scroll{max-height:none;overflow:visible}
    .table-card{box-shadow:none}
  }
</style>
</head>
<body>
<header>
  <div class="eyebrow">Avalon · Qwen4-35B-A3B · W7900D / ROCm</div>
  <h1>基准对照表（八档 A~H 大横表）</h1>
  <p class="sub">交互版：支持全文搜索、按 <b>类别</b> 筛选、按 <b>基准列</b> 显隐。数据源 <code>engine-llamaccp-avalon/BASELINE.md</code> §2，由 <code>engine-llamaccp-avalon/scripts/gen-baseline-table.py</code> 生成 —— 修改 BASELINE.md 后重跑脚本即可同步。</p>
</header>

<div class="toolbar">
  <div class="toolbar-inner">
    <div class="row1">
      <div class="search" id="searchWrap">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg>
        <input id="q" type="search" placeholder="搜索：显存 / swap / 降级 / 1731.9 / cache-ram …（按 / 聚焦）" autocomplete="off" aria-label="搜索表格">
        <button class="clear" id="clearBtn" type="button" aria-label="清空搜索">×</button>
      </div>
      <span class="count" id="count"></span>
      <button class="btn" id="resetBtn" type="button">重置</button>
    </div>
    <div class="filters">
      <div class="fgroup" id="catGroup"><span class="flabel">类别</span></div>
      <div class="fgroup" id="colGroup"><span class="flabel">列</span></div>
    </div>
  </div>
</div>

<div class="table-wrap">
  <div class="table-card">
    <div class="scroll" id="scroll">
      <table id="tbl">
        <thead><tr id="theadRow"></tr></thead>
        <tbody id="tbody"></tbody>
      </table>
      <div class="empty" id="empty" hidden>
        没有匹配的行 —— 试试更短的关键词，或 <b>重置</b> 筛选条件。<br>
        <button class="btn" id="emptyReset" type="button">重置全部筛选</button>
      </div>
    </div>
  </div>
</div>

<footer>
  数据源：<code>engine-llamaccp-avalon/BASELINE.md</code> §2「基准对照表」 · 生成脚本：<code>engine-llamaccp-avalon/scripts/gen-baseline-table.py</code> · 单文件离线可用，无外部依赖。
</footer>

<script id="table-data" type="application/json">__TABLE_DATA__</script>
<script>
(function(){
  var DATA = JSON.parse(document.getElementById('table-data').textContent);
  var headers = DATA.headers, rows = DATA.rows;           // rows[i] = {cells:[{t,h}], cat:''}
  var CATS = DATA.cats;                                    // ['配置','显存',...]
  var COL_KEYS = DATA.colKeys;                             // ['A','B',...] 与 headers 一一对应
  var CAT_IDX = DATA.catIdx, NOTE_IDX = DATA.noteIdx;

  var state = { q: '', cats: null, cols: {} };
  CATS.forEach(function(c){ state.cats = state.cats || new Set(); state.cats.add(c); });
  // 默认全部列可见
  COL_KEYS.forEach(function(k){ state.cols[k] = true; });

  var $ = function(id){ return document.getElementById(id); };
  var qInput = $('q'), tbody = $('tbody'), theadRow = $('theadRow');
  var countEl = $('count'), emptyEl = $('empty'), scrollEl = $('scroll');

  function esc(s){ return String(s).replace(/[&<>"]/g, function(c){ return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]; }); }

  /* ---------- 渲染表头 ---------- */
  function renderHead(){
    var h = '';
    headers.forEach(function(name, ci){
      var key = COL_KEYS[ci] || ('c' + ci);
      if (!state.cols[key]) { h += '<th data-key="' + key + '" hidden></th>'; return; }
      var cls = (key === 'F') ? 'f7' : (key === 'G' ? 'fg' : (key === 'H' ? 'fh' : ''));
      var m = name.match(/^(基准\s*[A-H])\s*(.*)$/);
      var main = m ? m[1] : name, sub = m ? m[2].replace(/^（|）$/g, '') : '';
      h += '<th data-key="' + key + '" class="' + cls + '">' + esc(main) +
           (sub ? '<span class="thsub">' + esc(sub) + '</span>' : '') + '</th>';
    });
    theadRow.innerHTML = h;
  }

  /* ---------- 渲染筛选 chips ---------- */
  function renderChips(){
    var cg = $('catGroup');
    var html = '<button class="chip" data-cat="__all" type="button" aria-pressed="' +
      (state.cats.size === CATS.length ? 'true' : 'false') + '">全部<span class="n">' + rows.length + '</span></button>';
    CATS.forEach(function(c){
      var n = rows.filter(function(r){ return r.cat === c; }).length;
      html += '<button class="chip" data-cat="' + esc(c) + '" type="button" aria-pressed="' +
        (state.cats.has(c) ? 'true' : 'false') + '">' + esc(c) + '<span class="n">' + n + '</span></button>';
    });
    cg.innerHTML = '<span class="flabel">类别</span>' + html;
    cg.querySelectorAll('.chip').forEach(function(b){
      b.addEventListener('click', function(){
        var c = b.dataset.cat;
        if (c === '__all') { state.cats = new Set(CATS); }
        else if (state.cats.has(c)) { state.cats.delete(c); }
        else { state.cats.add(c); }
        renderChips(); renderBody();
      });
    });

    var cg2 = $('colGroup');
    var h2 = '<span class="flabel">列</span>';
    headers.forEach(function(name, ci){
      var key = COL_KEYS[ci];
      var label = key === 'NOTE' ? '口径' : key === 'CAT' ? '类别' : key;
      var extra = key === 'F' ? ' f7' : (key === 'G' ? ' fg' : (key === 'H' ? ' fh' : ''));
      h2 += '<button class="chip colchip' + extra + '" data-key="' + key + '" type="button" aria-pressed="' +
        (state.cols[key] ? 'true' : 'false') + '" title="' + esc(name) + '">' + esc(label) + '</button>';
    });
    cg2.innerHTML = h2;
    cg2.querySelectorAll('.chip').forEach(function(b){
      b.addEventListener('click', function(){
        var k = b.dataset.key;
        state.cols[k] = !state.cols[k];
        b.setAttribute('aria-pressed', state.cols[k] ? 'true' : 'false');
        syncColumns();
        applyFilters();
      });
    });
  }

  function syncColumns(){
    var keys = [];
    headers.forEach(function(_, ci){ keys.push(COL_KEYS[ci]); });
    keys.forEach(function(k, ci){
      var show = state.cols[k];
      // 表头
      var ths = theadRow.children;
      if (ths[ci]) ths[ci].hidden = !show;
      // 表体（延迟到渲染后）
      tbody.querySelectorAll('tr').forEach(function(tr){
        var td = tr.children[ci];
        if (td) td.hidden = !show;
      });
    });
  }

  /* ---------- 渲染表体 ---------- */
  function hl(text, q){
    if (!q) return esc(text);
    var lo = text.toLowerCase(), ql = q.toLowerCase(), out = '', i = 0;
    while (true) {
      var p = lo.indexOf(ql, i);
      if (p < 0) { out += esc(text.slice(i)); break; }
      out += esc(text.slice(i, p)) + '<mark>' + esc(text.slice(p, p + ql.length)) + '</mark>';
      i = p + ql.length;
    }
    return out;
  }

  function cellClass(cell, ci, row){
    var key = COL_KEYS[ci];
    if (key === 'CAT') return 'cat';
    if (key === 'NOTE') return 'note';
    return /^—$|未测/.test(cell.t) ? 'bench unmeasured' : 'bench';
  }

  function renderBody(highlightQ){
    var q = (highlightQ || '').trim().toLowerCase();
    var html = '', shown = 0;
    rows.forEach(function(r){
      if (!state.cats.has(r.cat)) return;
      if (q) {
        var hay = r.cells.map(function(c){ return c.t; }).join(' ').toLowerCase();
        if (hay.indexOf(q) < 0) return;
      }
      shown++;
      var tds = '';
      r.cells.forEach(function(c, ci){
        var key = COL_KEYS[ci];
        var hidden = state.cols[key] ? '' : ' hidden';
        var text = q ? hl(c.t, q) : c.h;
        tds += '<td class="' + cellClass(c, ci, r) + '"' + hidden + '>' + text + '</td>';
      });
      html += '<tr>' + tds + '</tr>';
    });
    tbody.innerHTML = html;
    emptyEl.hidden = shown > 0;
    scrollEl.querySelector('table').style.display = shown > 0 ? '' : 'none';
    var total = rows.length;
    countEl.innerHTML = '显示 <b>' + shown + '</b> / ' + total + ' 行' +
      (q || state.cats.size !== CATS.length || Object.keys(state.cols).some(function(k){ return !state.cols[k]; }) ? ' <span style="color:var(--accent)">（已筛选）</span>' : '');
  }

  function applyFilters(){
    var q = qInput.value.trim();
    $('searchWrap').classList.toggle('has-value', q.length > 0);
    renderBody(q);
  }

  /* ---------- 事件 ---------- */
  qInput.addEventListener('input', applyFilters);
  qInput.addEventListener('keydown', function(e){ if (e.key === 'Escape') { qInput.value = ''; applyFilters(); } });
  $('clearBtn').addEventListener('click', function(){ qInput.value = ''; applyFilters(); qInput.focus(); });
  function resetAll(){
    qInput.value = '';
    state.cats = new Set(CATS);
    headers.forEach(function(_, ci){ state.cols[COL_KEYS[ci]] = true; });
    renderChips(); renderHead(); applyFilters();
  }
  $('resetBtn').addEventListener('click', resetAll);
  $('emptyReset').addEventListener('click', resetAll);
  document.addEventListener('keydown', function(e){
    if (e.key === '/' && document.activeElement !== qInput && !/^(INPUT|TEXTAREA)$/.test(document.activeElement.tagName)) {
      e.preventDefault(); qInput.focus(); qInput.select();
    }
  });

  renderChips();
  renderHead();
  applyFilters();
})();
</script>
</body>
</html>
"""


def build_data(headers: list[str], rows: list[list[str]], link_prefix: str = "") -> dict:
    """把表格行整理成前端需要的 JSON 结构。"""
    headers = [h.replace("**", "") for h in headers]
    # 列类型：A~H 为基准列；倒数第 2 列为类别；最后一列为口径说明
    cat_idx = len(headers) - 2
    note_idx = len(headers) - 1
    col_keys: list[str] = []
    for i, h in enumerate(headers):
        if i == cat_idx:
            col_keys.append("CAT")
        elif i == note_idx:
            col_keys.append("NOTE")
        else:
            m = re.search(r"基准\s*([A-H])", h)
            col_keys.append(m.group(1) if m else f"X{i}")

    cats: list[str] = []
    out_rows = []
    for r in rows:
        cat = r[cat_idx].strip()
        if cat not in cats:
            cats.append(cat)
        out_rows.append({
            "cat": cat,
            "cells": [{"t": md_inline_to_text(c), "h": md_inline_to_html(c, link_prefix)} for c in r],
        })
    return {"headers": headers, "rows": out_rows, "cats": cats,
            "colKeys": col_keys, "catIdx": cat_idx, "noteIdx": note_idx}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="生成可交互的基准对照表 HTML")
    here = Path(__file__).resolve().parent          # engine-llamaccp-avalon/scripts
    ap.add_argument("--src", default=str(here.parent / "BASELINE.md"), help="BASELINE.md 路径")
    ap.add_argument("--out", default=str(here.parent / "benchmarks" / "baseline-table.html"), help="输出 HTML 路径")
    args = ap.parse_args(argv)

    src = Path(args.src)
    out = Path(args.out)
    md_lines = src.read_text(encoding="utf-8").splitlines()
    headers, rows = extract_table(md_lines)
    # 相对链接重写：Markdown 相对 engine-llamaccp-avalon/，HTML 位于 engine-llamaccp-avalon/benchmarks/
    link_prefix = posixpath.relpath(src.parent.as_posix(), out.parent.as_posix()).rstrip("/")
    link_prefix = "" if link_prefix in (".", "") else link_prefix + "/"
    data = build_data(headers, rows, link_prefix)

    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    # 防止 JSON 里出现 </script> 提前闭合脚本块
    payload = payload.replace("</", "<\\/")

    html_out = TEMPLATE.replace("__TABLE_DATA__", payload)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_out, encoding="utf-8")
    print(f"OK  {len(rows)} 行 × {len(headers)} 列 → {out}  ({out.stat().st_size / 1024:.1f} KiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
