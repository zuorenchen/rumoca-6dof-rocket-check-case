"""HTML/CSS primitives, formatting helpers, XML/JSON loaders, and asset copying for the validation site."""

from __future__ import annotations

import html
import json
import math
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_REPO_URL = "https://github.com/zuorenchen/rumoca-6dof-rocket-check-case"

STYLE_CSS = """\
:root { color-scheme: light; }
* { box-sizing: border-box; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans", Helvetica, Arial, sans-serif;
  font-size: 14px;
  line-height: 1.5;
  color: #1f2328;
  background: #ffffff;
  max-width: 1120px;
  margin: 0 auto;
  padding: 24px 20px 48px;
}
h1, h2, h3 {
  font-weight: 600;
  line-height: 1.25;
  margin: 1.3em 0 0.55em;
}
h1 { font-size: 1.7em; margin-top: 0; padding-bottom: 0.3em; border-bottom: 1px solid #d0d7de; }
h2 { font-size: 1.3em; padding-bottom: 0.25em; border-bottom: 1px solid #d0d7de; }
h3 { font-size: 1.05em; }
p, ul { margin: 0.45em 0 0.8em; }
ul { padding-left: 1.5em; }
a { color: #0969da; text-decoration: none; }
a:hover { text-decoration: underline; }
code {
  font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
  font-size: 88%;
  background: #f6f8fa;
  padding: 0.12em 0.32em;
  border-radius: 4px;
}
hr { border: 0; border-top: 1px solid #d0d7de; margin: 1.6em 0; }
.meta { color: #656d76; font-size: 13px; margin: 0.3em 0 0.9em; }
.note { color: #57606a; font-size: 12.5px; margin: 0.4em 0 0.8em; }
.toc { font-size: 13px; margin: 0.6em 0 1.2em; line-height: 1.8; }
.toc-group { margin: 0.15em 0; }
.section-banner {
  font-size: 1.5em;
  margin: 1.6em 0 0.5em;
  padding: 0.3em 0.55em;
  border-left: 4px solid #0969da;
  border-bottom: 1px solid #d0d7de;
  background: #f6f8fa;
}
.section-banner.examples { border-left-color: #8250df; }
.placeholder-card {
  border: 1px dashed #d0d7de;
  border-radius: 6px;
  padding: 10px 14px;
  background: #f6f8fa;
  color: #57606a;
  font-size: 13px;
  margin: 0.5em 0 1em;
}
.badge {
  display: inline-block;
  font-size: 11px;
  font-weight: 600;
  padding: 1px 6px;
  border-radius: 10px;
  background: #ddf4ff;
  color: #0969da;
  vertical-align: middle;
  margin-left: 6px;
}
.table-wrap { overflow-x: auto; margin: 0.6em 0 1em; }
table { border-collapse: collapse; width: max-content; min-width: 100%; font-size: 12.5px; }
th, td {
  border: 1px solid #d0d7de;
  padding: 5px 8px;
  text-align: left;
  vertical-align: top;
  white-space: nowrap;
}
th { background: #f6f8fa; font-weight: 600; }
tbody tr:nth-child(even) { background: #f6f8fa; }
th.num, td.num { text-align: right; font-variant-numeric: tabular-nums; }
td.wrap, th.wrap { white-space: normal; }
figure { margin: 0.7em 0 1.1em; }
figure img, td img {
  display: block;
  max-width: 100%;
  height: auto;
  border: 1px solid #d0d7de;
  background: #fff;
}
figcaption { color: #57606a; font-size: 12px; margin-top: 4px; }
table.gallery { width: 100%; table-layout: fixed; }
table.gallery th:first-child, table.gallery td:first-child { width: 18%; white-space: normal; }
table.gallery td { vertical-align: middle; }
table.gallery img { width: 100%; }
.fig-grid-3 {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
  margin: 0.6em 0 1.2em;
}
.fig-grid-3 figure { margin: 0; }
@media (max-width: 900px) {
  .fig-grid-3 { grid-template-columns: 1fr; }
}
"""


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _fmt(val: Any, spec: str = ".2f", suffix: str = "", signed: bool = False) -> str:
    if val is None or not isinstance(val, (int, float)):
        return "—"
    if isinstance(val, float) and not math.isfinite(val):
        return "—"
    fmt_spec = f"+{spec}" if signed else spec
    return f"{format(val, fmt_spec)}{suffix}"


def _fmt_rtf(val: Any) -> str:
    if val is None or not isinstance(val, (int, float)):
        return "—"
    if val >= 1000.0:
        return f"{val:,.0f}×"
    if val >= 10.0:
        return f"{val:.1f}×"
    return f"{val:.1f}×"


def _fmt_ms_auto(val: Any) -> str:
    if val is None or not isinstance(val, (int, float)):
        return "—"
    if val >= 1000.0:
        return f"{val / 1000.0:.2f} s"
    return f"{val:.1f} ms"


def _load_json(path: Path) -> dict[str, Any] | list[Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_junit(path: Path) -> dict[str, int] | None:
    if not path.exists():
        return None
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    tests = sum(int(s.attrib.get("tests", 0)) for s in suites)
    failures = sum(int(s.attrib.get("failures", 0)) for s in suites)
    errors = sum(int(s.attrib.get("errors", 0)) for s in suites)
    skipped = sum(int(s.attrib.get("skipped", 0)) for s in suites)
    passed = tests - failures - errors - skipped
    return {"tests": tests, "passed": passed, "failures": failures, "errors": errors, "skipped": skipped}


def _resolve_git_sha() -> str:
    env_sha = os.environ.get("GITHUB_SHA", "").strip()
    if env_sha:
        return env_sha
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _render_table(headers: list[tuple[str, bool]], rows: list[list[tuple[str, bool]]], table_class: str = "") -> str:
    cls_attr = f' class="{table_class}"' if table_class else ""
    thead = "".join(f'<th{" class=\"num\"" if is_num else ""}>{label}</th>' for label, is_num in headers)
    tbody_rows = []
    for row in rows:
        cells = "".join(f'<td{" class=\"num\"" if is_num else ""}>{content}</td>' for content, is_num in row)
        tbody_rows.append(f"<tr>{cells}</tr>")
    return f'<div class="table-wrap"><table{cls_attr}><thead><tr>{thead}</tr></thead><tbody>{"".join(tbody_rows)}</tbody></table></div>'


def _figure(src: str, alt: str, caption: str) -> str:
    return (
        f'<figure><a href="{_esc(src)}">'
        f'<img src="{_esc(src)}" alt="{_esc(alt)}" loading="lazy"></a>'
        f"<figcaption>{caption}</figcaption></figure>"
    )


def _page_shell(title: str, css_href: str, body_html: str) -> str:
    return (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"  <title>{_esc(title)}</title>\n"
        f'  <link rel="stylesheet" href="{_esc(css_href)}">\n'
        "</head>\n"
        "<body>\n"
        f"{body_html}\n"
        "</body>\n"
        "</html>\n"
    )


def _copy_plots(results_dir: Path, out_dir: Path) -> None:
    src_plots = results_dir / "plots"
    dst_plots = out_dir / "plots"
    if dst_plots.exists():
        shutil.rmtree(dst_plots)
    if not src_plots.exists():
        dst_plots.mkdir(parents=True, exist_ok=True)
        return
    for root, _, files in os.walk(src_plots):
        rel_root = Path(root).relative_to(src_plots)
        for fname in files:
            if Path(fname).suffix.lower() not in {".png", ".svg", ".jpg", ".jpeg", ".webp"}:
                continue
            src_file = Path(root) / fname
            dst_file = dst_plots / rel_root / fname
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)
