import fs from "node:fs";
import path from "node:path";

const plans = [
  {
    source: "六周大模型后训练学习计划.md",
    output: "六周大模型后训练学习计划.html",
    title: "六周大模型后训练技术学习计划",
    subtitle: "2 周重启 + 六个技术单元 · τ² / SFT / DPO / GRPO · RTX 5070 Ti 16GB",
    switchHref: "./半年学习计划.html",
    switchLabel: "半年总路线",
    storageKey: "post-training-six-week-plan-progress-v2",
    accent: "#2563eb",
    accentDark: "#71a7ff",
    accentSoft: "#dbeafe",
    accentSoftDark: "#1d3151",
  },
  {
    source: "半年学习计划.md",
    output: "半年学习计划.html",
    title: "半年换工作学习计划（低摩擦重启版）",
    subtitle: "2026-08-29 → 2027-03-14 · 2 周重启期 + 26 周 · VitaAgent-CN / 求职路线",
    switchHref: "./六周大模型后训练学习计划.html",
    switchLabel: "六周技术计划",
    storageKey: "post-training-half-year-plan-progress-v1",
    accent: "#7c3aed",
    accentDark: "#a78bfa",
    accentSoft: "#ede9fe",
    accentSoftDark: "#30245a",
  },
];

const escapeHtml = (value) =>
  String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");

const escapeAttr = (value) =>
  escapeHtml(value).replaceAll('"', "&quot;").replaceAll("'", "&#39;");

function cleanHeadingText(value) {
  return value
    .replace(/!\[([^\]]*)\]\([^)]+\)/g, "$1")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .replace(/[`*_~]/g, "")
    .trim();
}

function createSlugger() {
  const used = new Map();
  return (value) => {
    const base =
      cleanHeadingText(value)
        .normalize("NFKC")
        .toLowerCase()
        .replace(/[^\p{Letter}\p{Number}]+/gu, "-")
        .replace(/^-+|-+$/g, "") || "section";
    const count = used.get(base) || 0;
    used.set(base, count + 1);
    return count ? `${base}-${count + 1}` : base;
  };
}

function fnv1a(value) {
  let hash = 0x811c9dc5;
  for (let index = 0; index < value.length; index += 1) {
    hash ^= value.charCodeAt(index);
    hash = Math.imul(hash, 0x01000193);
  }
  return (hash >>> 0).toString(36);
}

function renderInline(source) {
  const tokens = [];
  const hold = (html) => {
    const token = `\u0000${tokens.length}\u0000`;
    tokens.push(html);
    return token;
  };

  let value = String(source);
  value = value.replace(/`([^`\n]+)`/g, (_, code) =>
    hold(`<code>${escapeHtml(code)}</code>`),
  );
  value = value.replace(/\[([^\]]+)\]\(([^)\s]+)(?:\s+"[^"]*")?\)/g, (_, label, href) => {
    const isExternal = /^[a-z][a-z\d+.-]*:/i.test(href);
    const targetHref =
      !isExternal && href.toLowerCase().includes(".md")
        ? href.replace(/\.md(?=($|#))/i, ".html")
        : href;
    const extra = isExternal ? ' target="_blank" rel="noopener noreferrer"' : "";
    return hold(`<a href="${escapeAttr(targetHref)}"${extra}>${renderInline(label)}</a>`);
  });
  value = escapeHtml(value);
  value = value
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/~~([^~]+)~~/g, "<del>$1</del>")
    .replace(/(^|[\s（(])\*([^*\n]+)\*(?=$|[\s，。；：！？、）)])/g, "$1<em>$2</em>");
  value = value.replace(/\u0000(\d+)\u0000/g, (_, index) => tokens[Number(index)]);
  return value;
}

function splitTableRow(line) {
  let value = line.trim();
  if (value.startsWith("|")) value = value.slice(1);
  if (value.endsWith("|")) value = value.slice(0, -1);
  return value.split("|").map((cell) => cell.trim());
}

function isTableSeparator(line) {
  const cells = splitTableRow(line);
  return (
    cells.length > 0 &&
    cells.every((cell) => /^:?-{3,}:?$/.test(cell.replace(/\s/g, "")))
  );
}

function isBlockStart(lines, index) {
  const line = lines[index] ?? "";
  const next = lines[index + 1] ?? "";
  return (
    !line.trim() ||
    /^#{1,6}\s+/.test(line) ||
    /^```/.test(line) ||
    /^>\s?/.test(line) ||
    /^\s*[-*+]\s+/.test(line) ||
    /^\s*\d+\.\s+/.test(line) ||
    /^\s*(---+|\*\*\*+)\s*$/.test(line) ||
    (line.trim().startsWith("|") && isTableSeparator(next))
  );
}

function markdownToHtml(markdown, documentKey) {
  const lines = markdown.replace(/\r\n?/g, "\n").split("\n");
  const slug = createSlugger();
  const headings = [];
  const output = [];
  let taskIndex = 0;
  let index = 0;

  while (index < lines.length) {
    const line = lines[index];
    if (!line.trim()) {
      index += 1;
      continue;
    }

    const heading = line.match(/^(#{1,6})\s+(.+)$/);
    if (heading) {
      const markdownLevel = heading[1].length;
      if (markdownLevel > 1) {
        const htmlLevel = Math.min(6, markdownLevel);
        const id = slug(heading[2]);
        const text = cleanHeadingText(heading[2]);
        headings.push({ level: markdownLevel, id, text });
        output.push(
          `<h${htmlLevel} id="${escapeAttr(id)}">${renderInline(heading[2])}</h${htmlLevel}>`,
        );
      }
      index += 1;
      continue;
    }

    if (/^```/.test(line)) {
      const language = line.slice(3).trim();
      const code = [];
      index += 1;
      while (index < lines.length && !/^```/.test(lines[index])) {
        code.push(lines[index]);
        index += 1;
      }
      if (index < lines.length) index += 1;
      const className = language ? ` class="language-${escapeAttr(language)}"` : "";
      output.push(`<pre><code${className}>${escapeHtml(code.join("\n"))}</code></pre>`);
      continue;
    }

    if (/^>\s?/.test(line)) {
      const quoteLines = [];
      while (index < lines.length && /^>\s?/.test(lines[index])) {
        quoteLines.push(lines[index].replace(/^>\s?/, ""));
        index += 1;
      }
      const paragraphs = quoteLines
        .join("\n")
        .split(/\n\s*\n/)
        .map((part) => part.replace(/\n/g, " ").trim())
        .filter(Boolean)
        .map((part) => `<p>${renderInline(part)}</p>`)
        .join("\n");
      output.push(`<blockquote>${paragraphs}</blockquote>`);
      continue;
    }

    if (line.trim().startsWith("|") && isTableSeparator(lines[index + 1] ?? "")) {
      const headerCells = splitTableRow(line);
      const alignCells = splitTableRow(lines[index + 1]);
      const alignments = alignCells.map((cell) => {
        const compact = cell.replace(/\s/g, "");
        if (compact.startsWith(":") && compact.endsWith(":")) return "center";
        if (compact.endsWith(":")) return "right";
        return "left";
      });
      const rows = [];
      index += 2;
      while (index < lines.length && lines[index].trim().startsWith("|")) {
        rows.push(splitTableRow(lines[index]));
        index += 1;
      }
      const head = headerCells
        .map((cell, cellIndex) => {
          const align = alignments[cellIndex] || "left";
          const style = align === "left" ? "" : ` style="text-align:${align}"`;
          return `<th${style}>${renderInline(cell)}</th>`;
        })
        .join("");
      const body = rows
        .map(
          (row) =>
            `<tr>${headerCells
              .map((_, cellIndex) => {
                const align = alignments[cellIndex] || "left";
                const style = align === "left" ? "" : ` style="text-align:${align}"`;
                return `<td${style}>${renderInline(row[cellIndex] || "")}</td>`;
              })
              .join("")}</tr>`,
        )
        .join("\n");
      output.push(
        `<div class="table-wrap"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`,
      );
      continue;
    }

    const unordered = line.match(/^\s*[-*+]\s+(.+)$/);
    if (unordered) {
      const items = [];
      while (index < lines.length) {
        const match = lines[index].match(/^\s*[-*+]\s+(.+)$/);
        if (!match) break;
        let item = match[1];
        const task = item.match(/^\[([ xX])\]\s+(.+)$/);
        if (task) {
          taskIndex += 1;
          const checked = task[1].toLowerCase() === "x";
          const taskText = task[2];
          const taskId = `${documentKey}-${fnv1a(`${taskText}:${taskIndex}`)}`;
          items.push(
            `<li class="task-item${checked ? " is-done" : ""}"><input type="checkbox" data-task-id="${escapeAttr(taskId)}" aria-label="完成任务"${checked ? " checked" : ""}> ${renderInline(taskText)}</li>`,
          );
        } else {
          items.push(`<li>${renderInline(item)}</li>`);
        }
        index += 1;
      }
      output.push(`<ul>${items.join("\n")}</ul>`);
      continue;
    }

    const ordered = line.match(/^\s*\d+\.\s+(.+)$/);
    if (ordered) {
      const items = [];
      while (index < lines.length) {
        const match = lines[index].match(/^\s*\d+\.\s+(.+)$/);
        if (!match) break;
        items.push(`<li>${renderInline(match[1])}</li>`);
        index += 1;
      }
      output.push(`<ol>${items.join("\n")}</ol>`);
      continue;
    }

    if (/^\s*(---+|\*\*\*+)\s*$/.test(line)) {
      output.push("<hr>");
      index += 1;
      continue;
    }

    const paragraph = [line.trim()];
    index += 1;
    while (index < lines.length && !isBlockStart(lines, index)) {
      paragraph.push(lines[index].trim());
      index += 1;
    }
    output.push(`<p>${renderInline(paragraph.join(" "))}</p>`);
  }

  return { html: output.join("\n"), headings, taskCount: taskIndex };
}

function pageStyles(plan) {
  return `
  * { box-sizing: border-box; }
  :root {
    color-scheme: light;
    --bg: #f3f6fb;
    --panel: #ffffff;
    --panel-soft: #f8fafc;
    --ink: #1f2937;
    --muted: #64748b;
    --line: #dbe3ee;
    --brand: ${plan.accent};
    --brand-soft: ${plan.accentSoft};
    --green: #138a63;
    --code-bg: #101827;
    --code-ink: #e5edf7;
    --header: #172033;
    --shadow: 0 10px 28px rgba(25, 40, 70, 0.08);
  }
  html[data-theme="dark"] {
    color-scheme: dark;
    --bg: #0f1520;
    --panel: #171f2d;
    --panel-soft: #111925;
    --ink: #e5eaf2;
    --muted: #9ca9bc;
    --line: #2b384b;
    --brand: ${plan.accentDark};
    --brand-soft: ${plan.accentSoftDark};
    --green: #43c99a;
    --code-bg: #0a0f18;
    --code-ink: #dce7f5;
    --header: #0b111c;
    --shadow: 0 12px 32px rgba(0, 0, 0, 0.28);
  }
  html { scroll-behavior: smooth; scroll-padding-top: 128px; }
  body {
    margin: 0;
    color: var(--ink);
    background:
      radial-gradient(circle at 92% 8%, color-mix(in srgb, var(--brand) 9%, transparent), transparent 28rem),
      var(--bg);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", Arial, sans-serif;
    line-height: 1.75;
  }
  .topbar {
    position: sticky;
    top: 0;
    z-index: 50;
    color: #fff;
    background: color-mix(in srgb, var(--header) 96%, var(--brand));
    box-shadow: 0 5px 22px rgba(0,0,0,.22);
  }
  .topbar-inner {
    max-width: 1380px;
    margin: 0 auto;
    padding: 17px 24px 14px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;
  }
  .title-group { min-width: 0; }
  .page-title { margin: 0; font-size: 22px; line-height: 1.25; }
  .page-subtitle { margin-top: 5px; color: rgba(255,255,255,.68); font-size: 12px; }
  .actions { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; justify-content: flex-end; }
  button, .source-link {
    border: 1px solid rgba(255,255,255,.22);
    border-radius: 7px;
    padding: 8px 11px;
    color: #fff;
    background: rgba(255,255,255,.08);
    font: inherit;
    font-size: 12px;
    line-height: 1;
    text-decoration: none;
    cursor: pointer;
  }
  button:hover, .source-link:hover { background: rgba(255,255,255,.16); }
  button:focus-visible, .source-link:focus-visible, a:focus-visible, input:focus-visible {
    outline: 3px solid color-mix(in srgb, var(--brand) 48%, white);
    outline-offset: 2px;
  }
  .progress-row {
    max-width: 1380px;
    margin: 0 auto;
    padding: 0 24px 12px;
    display: grid;
    grid-template-columns: 1fr auto;
    gap: 12px;
    align-items: center;
  }
  .progress-track { height: 7px; overflow: hidden; border-radius: 999px; background: rgba(255,255,255,.15); }
  .progress-fill { width: 0; height: 100%; border-radius: 999px; background: linear-gradient(90deg,#60a5fa,#34d399,#fbbf24); transition: width .25s ease; }
  .progress-text { min-width: 108px; text-align: right; color: rgba(255,255,255,.72); font-size: 12px; }
  .layout {
    max-width: 1380px;
    margin: 0 auto;
    padding: 22px 24px 60px;
    display: grid;
    grid-template-columns: 292px minmax(0, 1fr);
    gap: 22px;
  }
  .sidebar {
    position: sticky;
    top: 112px;
    align-self: start;
    max-height: calc(100vh - 132px);
    overflow: hidden;
    display: flex;
    flex-direction: column;
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 12px;
    box-shadow: var(--shadow);
  }
  .sidebar-head { padding: 13px; border-bottom: 1px solid var(--line); }
  .sidebar-title { margin-bottom: 9px; color: var(--muted); font-size: 12px; font-weight: 700; }
  .toc-search {
    width: 100%;
    border: 1px solid var(--line);
    border-radius: 7px;
    padding: 8px 9px;
    color: var(--ink);
    background: var(--panel-soft);
    outline: none;
  }
  .toc-search:focus { border-color: var(--brand); box-shadow: 0 0 0 3px color-mix(in srgb, var(--brand) 18%, transparent); }
  .toc { padding: 5px 0; overflow: auto; }
  .toc-link {
    display: block;
    border-left: 3px solid transparent;
    padding: 7px 12px;
    color: var(--muted);
    text-decoration: none;
    font-size: 12px;
    line-height: 1.4;
  }
  .toc-link.level-2 { color: var(--ink); font-weight: 650; padding-top: 9px; }
  .toc-link.level-3 { padding-left: 25px; }
  .toc-link:hover { color: var(--brand); background: var(--panel-soft); }
  .toc-link.active { color: var(--brand); border-left-color: var(--brand); background: var(--brand-soft); }
  article {
    min-width: 0;
    padding: 22px 28px 42px;
    background: color-mix(in srgb, var(--panel) 97%, transparent);
    border: 1px solid var(--line);
    border-radius: 12px;
    box-shadow: var(--shadow);
  }
  article > blockquote:first-child {
    margin-top: 0;
    border: 1px solid var(--line);
    border-left: 4px solid var(--brand);
    border-radius: 8px;
    background: linear-gradient(135deg, var(--panel-soft), color-mix(in srgb, var(--brand-soft) 42%, var(--panel)));
  }
  h2, h3, h4 { scroll-margin-top: 128px; line-height: 1.35; }
  h2 { margin: 38px 0 16px; padding: 15px 0 10px; border-bottom: 2px solid var(--line); font-size: 23px; }
  h2:first-child { margin-top: 0; }
  h3 { margin: 28px 0 12px; color: var(--brand); font-size: 18px; }
  h4 { margin: 22px 0 10px; font-size: 15px; }
  p { margin: 10px 0; }
  a { color: var(--brand); text-underline-offset: 3px; }
  blockquote { margin: 15px 0; padding: 10px 15px; color: var(--muted); border-left: 4px solid var(--brand); background: var(--panel-soft); }
  blockquote p { margin: 4px 0; }
  ul, ol { padding-left: 24px; }
  li { margin: 5px 0; }
  li::marker { color: var(--muted); }
  .task-item { position: relative; list-style: none; margin-left: -22px; padding-left: 29px; }
  .task-item input { position: absolute; left: 0; top: .42em; width: 17px; height: 17px; accent-color: var(--green); cursor: pointer; }
  .task-item.is-done { color: var(--muted); text-decoration: line-through; }
  code {
    border: 1px solid var(--line);
    border-radius: 4px;
    padding: 1px 5px;
    color: var(--ink);
    background: var(--panel-soft);
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: .9em;
  }
  pre { overflow: auto; margin: 14px 0; padding: 15px 17px; border-radius: 8px; color: var(--code-ink); background: var(--code-bg); line-height: 1.55; }
  pre code { border: 0; padding: 0; color: inherit; background: transparent; font-size: 12px; }
  .table-wrap { width: 100%; margin: 14px 0 20px; overflow-x: auto; border: 1px solid var(--line); border-radius: 8px; }
  table { width: 100%; min-width: 620px; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 10px 12px; border-right: 1px solid var(--line); border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; }
  th:last-child, td:last-child { border-right: 0; }
  tr:last-child td { border-bottom: 0; }
  th { color: var(--ink); background: var(--panel-soft); white-space: nowrap; }
  tbody tr:hover { background: color-mix(in srgb, var(--brand-soft) 45%, transparent); }
  hr { height: 1px; margin: 28px 0; border: 0; background: var(--line); }
  .back-top { position: fixed; right: 22px; bottom: 22px; z-index: 30; width: 42px; height: 42px; border: 0; border-radius: 999px; color: #fff; background: var(--brand); box-shadow: var(--shadow); font-size: 17px; }
  .back-top:hover { background: var(--brand); filter: brightness(1.08); }
  @media (max-width: 920px) {
    .layout { grid-template-columns: 1fr; padding: 14px 12px 44px; }
    .sidebar { position: relative; top: auto; max-height: 290px; }
    article { padding: 18px 16px 34px; }
    .topbar-inner { align-items: flex-start; padding: 14px 14px 11px; }
    .progress-row { padding: 0 14px 10px; }
    .page-title { font-size: 18px; }
    h2 { font-size: 20px; }
  }
  @media (max-width: 620px) {
    .topbar-inner { display: block; }
    .actions { margin-top: 10px; justify-content: flex-start; }
    .page-subtitle { display: none; }
    .progress-row { grid-template-columns: 1fr; gap: 6px; }
    .progress-text { text-align: left; }
  }
  @media print {
    :root { --bg: #fff; --panel: #fff; --ink: #111; --muted: #555; --line: #ccc; }
    .topbar, .sidebar, .back-top { display: none !important; }
    .layout { display: block; max-width: none; padding: 0; }
    article { border: 0; box-shadow: none; padding: 0; }
    h2, h3 { break-after: avoid; }
    pre, table, blockquote { break-inside: avoid; }
    a { color: inherit; text-decoration: none; }
  }`;
}

function renderPage(plan, converted) {
  const toc = converted.headings
    .filter((heading) => heading.level === 2 || heading.level === 3)
    .map(
      (heading) =>
        `<a class="toc-link level-${heading.level}" href="#${escapeAttr(heading.id)}">${escapeHtml(heading.text)}</a>`,
    )
    .join("\n");

  return `<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="color-scheme" content="light dark">
<meta name="description" content="${escapeAttr(plan.subtitle)}">
<title>${escapeHtml(plan.title)}</title>
<style>${pageStyles(plan)}
</style>
</head>
<body>
<header class="topbar">
  <div class="topbar-inner">
    <div class="title-group">
      <h1 class="page-title">${escapeHtml(plan.title)}</h1>
      <div class="page-subtitle">${escapeHtml(plan.subtitle)}</div>
    </div>
    <div class="actions">
      <a class="source-link" href="${escapeAttr(plan.switchHref)}">${escapeHtml(plan.switchLabel)}</a>
      <a class="source-link" href="./${escapeAttr(plan.source)}">查看 Markdown</a>
      <button id="theme-toggle" type="button">暗色模式</button>
      <button id="print" type="button">打印 / PDF</button>
      <button id="reset" type="button">清空进度</button>
    </div>
  </div>
  <div class="progress-row">
    <div class="progress-track" role="progressbar" aria-label="计划完成进度" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0"><div class="progress-fill" id="progress-fill"></div></div>
    <div class="progress-text" id="progress-text">0 / ${converted.taskCount} 项 · 0%</div>
  </div>
</header>
<div class="layout">
  <aside class="sidebar">
    <div class="sidebar-head">
      <div class="sidebar-title">文档目录 · ${converted.headings.filter((heading) => heading.level === 2).length} 个章节</div>
      <input class="toc-search" id="toc-search" type="search" placeholder="筛选目录…" aria-label="筛选目录">
    </div>
    <nav class="toc" id="toc">${toc}</nav>
  </aside>
  <article id="content">${converted.html}</article>
</div>
<button class="back-top" id="back-top" type="button" aria-label="返回顶部">↑</button>
<script>
(() => {
  const storageKey = ${JSON.stringify(plan.storageKey)};
  const themeKey = 'learning-plan-theme';
  const boxes = [...document.querySelectorAll('input[data-task-id]')];
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem(storageKey) || '{}'); } catch (_) { saved = {}; }

  function updateProgress() {
    let completed = 0;
    boxes.forEach(box => {
      const done = Boolean(saved[box.dataset.taskId]) || (box.defaultChecked && !(box.dataset.taskId in saved));
      box.checked = done;
      box.closest('li')?.classList.toggle('is-done', done);
      if (done) completed += 1;
    });
    const total = boxes.length;
    const pct = total ? Math.round(completed * 100 / total) : 0;
    document.getElementById('progress-fill').style.width = pct + '%';
    document.getElementById('progress-text').textContent = \`\${completed} / \${total} 项 · \${pct}%\`;
    document.querySelector('.progress-track').setAttribute('aria-valuenow', String(pct));
  }

  boxes.forEach(box => box.addEventListener('change', () => {
    saved[box.dataset.taskId] = box.checked;
    localStorage.setItem(storageKey, JSON.stringify(saved));
    updateProgress();
  }));

  document.getElementById('reset').addEventListener('click', () => {
    if (!confirm('确定清空这份计划的全部勾选进度吗？')) return;
    saved = {};
    boxes.forEach(box => { saved[box.dataset.taskId] = false; });
    localStorage.setItem(storageKey, JSON.stringify(saved));
    updateProgress();
  });

  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    document.getElementById('theme-toggle').textContent = theme === 'dark' ? '浅色模式' : '暗色模式';
  }
  const initialTheme = localStorage.getItem(themeKey) || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
  applyTheme(initialTheme);
  document.getElementById('theme-toggle').addEventListener('click', () => {
    const theme = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    localStorage.setItem(themeKey, theme);
    applyTheme(theme);
  });

  document.getElementById('print').addEventListener('click', () => window.print());
  document.getElementById('back-top').addEventListener('click', () => window.scrollTo({top: 0, behavior: 'smooth'}));

  const tocLinks = [...document.querySelectorAll('.toc-link')];
  document.getElementById('toc-search').addEventListener('input', event => {
    const query = event.target.value.trim().toLowerCase();
    tocLinks.forEach(link => { link.style.display = link.textContent.toLowerCase().includes(query) ? '' : 'none'; });
  });

  const sectionMap = new Map(tocLinks.map(link => [decodeURIComponent(link.hash.slice(1)), link]));
  const observer = new IntersectionObserver(entries => {
    const visible = entries.filter(entry => entry.isIntersecting).sort((a,b) => a.boundingClientRect.top - b.boundingClientRect.top);
    if (!visible.length) return;
    tocLinks.forEach(link => link.classList.remove('active'));
    sectionMap.get(visible[0].target.id)?.classList.add('active');
  }, { rootMargin: '-115px 0px -72% 0px', threshold: 0 });
  document.querySelectorAll('h2[id], h3[id]').forEach(heading => observer.observe(heading));

  updateProgress();
})();
</script>
</body>
</html>
`;
}

for (const plan of plans) {
  const sourcePath = path.resolve(plan.source);
  const outputPath = path.resolve(plan.output);
  const markdown = fs.readFileSync(sourcePath, "utf8");
  const converted = markdownToHtml(markdown, path.basename(plan.source, ".md"));
  fs.writeFileSync(outputPath, renderPage(plan, converted), "utf8");
  console.log(
    `${plan.output}: ${converted.headings.length} headings, ${converted.taskCount} tasks`,
  );
}
