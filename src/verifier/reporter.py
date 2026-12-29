import html
import json

from src.verifier.schemas import VerifierReport


def render_json_report(report: VerifierReport) -> str:
    return report.model_dump_json(indent=2)


def render_html_report(report: VerifierReport) -> str:
    esc = html.escape
    verdict_color = {
        "MATCH": "#10b981",
        "MISMATCH": "#ef4444",
        "INCONCLUSIVE": "#f59e0b",
    }.get(report.verdict, "#94a3b8")

    rows_html: list[str] = []
    for st in report.stages:
        sc = {
            "MATCH": "#10b981",
            "MISMATCH": "#ef4444",
            "INCONCLUSIVE": "#f59e0b",
            "SKIPPED": "#64748b",
        }.get(st.status, "#94a3b8")
        loc = f"Cell {st.notebook_cell}" if st.notebook_cell is not None else "—"
        ref_loc = esc(st.refactored_location) if st.refactored_location else "—"
        cause = esc(st.likely_cause) if st.likely_cause else "—"
        rows_html.append(
            f"<tr>"
            f"<td><code>{esc(st.stage)}</code></td>"
            f"<td><span class='pill' style='border-color:{sc};color:{sc}'>{esc(st.status)}</span></td>"
            f"<td>{esc(st.details)}</td>"
            f"<td>{loc}</td>"
            f"<td><code>{ref_loc}</code></td>"
            f"<td>{cause}</td>"
            f"</tr>"
        )

    div_block = ""
    if report.first_divergence is not None:
        d = report.first_divergence
        examples = esc(json.dumps(d.example_rows, indent=2)) if d.example_rows else "[]"
        summary = esc(json.dumps(d.diff_summary, indent=2)) if d.diff_summary else "{}"
        div_block = f"""
        <section class="card err">
          <h2>First Divergence: <code>{esc(d.stage)}</code></h2>
          <p><strong>Likely cause:</strong> {esc(d.likely_cause or d.details)}</p>
          <p><strong>Notebook cell:</strong> {d.notebook_cell if d.notebook_cell is not None else 'n/a'} &nbsp;|&nbsp;
             <strong>Refactored location:</strong> <code>{esc(d.refactored_location or 'n/a')}</code></p>
          <h3>Summary</h3>
          <pre>{summary}</pre>
          <h3>Example Differing Rows</h3>
          <pre>{examples}</pre>
        </section>"""

    warnings_html = ""
    if report.warnings:
        items = "".join(f"<li>{esc(w)}</li>" for w in report.warnings)
        warnings_html = f"<section class='card'><h2>Warnings</h2><ul>{items}</ul></section>"

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Refactor Verifier Report — {esc(report.verdict)}</title>
<style>
  body {{ margin:0; font-family:ui-sans-serif,system-ui,-apple-system,sans-serif; background:#0b1120; color:#e2e8f0; padding:28px; }}
  .wrap {{ max-width:1100px; margin:0 auto; display:grid; gap:18px; }}
  .card {{ background:#111827; border:1px solid #1e293b; border-radius:12px; padding:18px 20px; }}
  .card.err {{ border-color:#7f1d1d; background:#1c1216; }}
  .head {{ display:flex; align-items:center; justify-content:space-between; gap:16px; flex-wrap:wrap; }}
  .verdict {{ font-size:22px; font-weight:700; padding:6px 16px; border-radius:999px; border:2px solid {verdict_color}; color:{verdict_color}; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ text-align:left; padding:10px 8px; border-bottom:1px solid #1e293b; vertical-align:top; }}
  th {{ color:#94a3b8; font-weight:600; font-size:12px; text-transform:uppercase; letter-spacing:.04em; }}
  .pill {{ display:inline-block; padding:2px 8px; border:1px solid; border-radius:999px; font-size:11px; font-weight:600; }}
  pre {{ background:#020617; border:1px solid #1e293b; border-radius:8px; padding:12px; overflow:auto; font-size:12px; }}
  code {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; }}
  .meta {{ color:#94a3b8; font-size:12px; }}
</style>
</head>
<body>
<div class="wrap">
  <section class="card">
    <div class="head">
      <div>
        <h1 style="margin:0 0 6px 0;font-size:20px;">Refactor Verifier Report</h1>
        <div class="meta">{esc(report.reason)} · deterministic={report.deterministic} · {esc(report.generated_at)}</div>
      </div>
      <div class="verdict">{esc(report.verdict)}</div>
    </div>
  </section>
  {div_block}
  <section class="card">
    <h2 style="margin-top:0;">Stage-by-Stage Comparison</h2>
    <table>
      <thead>
        <tr><th>Stage</th><th>Status</th><th>Details</th><th>Notebook</th><th>Refactored</th><th>Likely Cause</th></tr>
      </thead>
      <tbody>{''.join(rows_html)}</tbody>
    </table>
  </section>
  {warnings_html}
</div>
</body>
</html>
"""
