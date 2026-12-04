"""Build a self-contained, offline explorer of a completed model study."""

import argparse
import json
import os
from pathlib import Path
from urllib.parse import quote

from .learning.evaluation import reconstruct_trace
from .learning.study import digest


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _artifact(study, filename):
    path = (study / filename).resolve()
    if not path.is_relative_to(study) or not path.is_file():
        raise ValueError("Missing or out-of-study artifact")
    return path


def _link(path, output):
    # Explicit dot prefix also prevents a colon-bearing filename becoming a URL scheme.
    return "./" + quote(Path(os.path.relpath(path, output.parent)).as_posix(), safe="/")


def collect(study, output):
    study = Path(study).resolve()
    output = Path(output).resolve()
    registry = _read(study / "registry.json")
    manifest = _read(study / "manifest.json")
    frozen = digest(manifest)
    if frozen != registry["manifest_sha256"]:
        raise ValueError("Registry references a different manifest")
    specs = manifest["splits"]["test"]
    models = []
    observations = []
    known = {}
    for name, entry in registry["variants"].items():
        path = _artifact(study, entry["evaluation"])
        evaluation = _read(path)
        expected_id = digest(
            {"base": registry["base"], "revision": registry["revision"], "variant": entry}
        )
        if (
            evaluation["variant_sha256"] != expected_id
            or evaluation["variant"] != name
            or evaluation["manifest_sha256"] != frozen
        ):
            raise ValueError(f"Unbound evaluation for {name}")
        rows = []
        for spec, record in zip(specs, evaluation["episodes"], strict=True):
            trace = reconstruct_trace(spec, record)
            steps = []
            for step in trace["steps"]:
                observation = step["observation"]
                key = digest(observation)
                if key not in known:
                    known[key] = len(observations)
                    observations.append(observation)
                steps.append([known[key], step["action"]])
            rows.append(
                {
                    "id": spec["id"],
                    "domain": spec["domain"],
                    "family": spec["family"],
                    "group": spec["group"],
                    "steps": steps,
                    "outcome": trace["outcome"],
                    "termination": trace["termination"],
                    "tokens": record["tokens"],
                    "seconds": record["inference_s"],
                }
            )
        item = {"name": name, "episodes": rows, "evaluation": _link(path, output), "curve": []}
        if "run" in entry:
            run = _artifact(study, entry["run"])
            info = _read(run)
            if info["manifest_sha256"] != frozen:
                raise ValueError("Run references a different manifest")
            curve = run.with_name("curve.json")
            item.update(
                run=_link(run, output),
                seed=info["seed"],
                curve=_read(curve),
                curve_source=_link(curve, output),
            )
        models.append(item)
    return {
        "base": registry["base"],
        "revision": registry["revision"],
        "manifest": _link(study / "manifest.json", output),
        "digest": frozen,
        "registry": _link(study / "registry.json", output),
        "models": models,
        "observations": observations,
    }


def render(data):
    # JSON script data must not contain an HTML end-tag even inside a JSON string.
    payload = json.dumps(data, allow_nan=False, ensure_ascii=True, separators=(",", ":"))
    return PAGE.replace(
        "__STUDY_JSON__",
        payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("experiments/release"))
    parser.add_argument("--out", type=Path, default=Path("reports/explorer.html"))
    args = parser.parse_args(argv)
    html = render(collect(args.study, args.out))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(args.out)


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Post-training study explorer</title>
<style>
:root {
  color-scheme: light;
  --ink: #15272a;
  --accent: #136c62;
  --sub: #475c5c;
  --line: #cbd9d4;
  --sheet: #fff;
  --wash: #eff5f1;
  --warm: #a13f28;
  font-family: Inter, "Segoe UI", system-ui, sans-serif;
  color: var(--ink);
  background: #f5f7f4;
}
* {
  box-sizing: border-box;
}
body {
  margin: 0;
}
main,
header > div {
  max-width: 1260px;
  margin: auto;
  padding: 1.4rem clamp(1rem, 4vw, 3.6rem);
}
header {
  background: #133d3b;
  color: #fff;
  border-bottom: 5px solid #9abdaf;
}
h1 {
  font:
    500 clamp(1.95rem, 4vw, 3.3rem)/1.1 Georgia,
    serif;
  margin: 0.15rem 0 0.7rem;
}
header p {
  margin: 0.4rem 0;
  overflow-wrap: anywhere;
}
a {
  color: #075d54;
  text-underline-offset: 0.15em;
}
header a {
  color: #e4f4ec;
}
h2 {
  font:
    500 1.55rem/1.2 Georgia,
    serif;
  margin: 0 0 0.85rem;
}
h3 {
  font-size: 1.05rem;
  margin: 0.4rem 0;
}
section {
  padding: 1.2rem;
  background: var(--sheet);
  border: 1px solid var(--line);
  border-radius: 0.4rem;
  margin: 0.85rem 0;
}
label {
  font-size: 0.88rem;
  font-weight: 600;
  display: grid;
  gap: 0.28rem;
  flex: 1;
}
select {
  border: 1px solid #98aba5;
  border-radius: 0.25rem;
  background: white;
  color: var(--ink);
  padding: 0.55rem 0.7rem;
  font: inherit;
  min-width: 0;
  max-width: 100%;
}
small,
caption,
.detail {
  color: var(--sub);
  font-size: 0.87rem;
  line-height: 1.5;
}
.filters {
  display: flex;
  gap: 0.9rem;
  flex-wrap: wrap;
}
.filters label {
  min-width: 9rem;
}
.grid {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1.15fr);
  gap: 1rem;
}
.grid > div {
  min-width: 0;
}
.scroll {
  overflow: auto;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-variant-numeric: tabular-nums;
  font-size: 0.9rem;
}
th,
td {
  text-align: left;
  padding: 0.47rem 0.5rem;
  border-bottom: 1px solid var(--line);
  white-space: nowrap;
}
th {
  color: var(--sub);
  font-size: 0.8rem;
}
td:first-child {
  font-weight: 600;
}
tr.selected {
  background: var(--wash);
}
button {
  font: inherit;
  color: var(--accent);
  border: 0;
  background: transparent;
  text-align: left;
  text-decoration: underline;
  cursor: pointer;
  padding: 0.12rem 0;
}
button:focus-visible,
a:focus-visible,
select:focus-visible {
  outline: 3px solid #d08434;
  outline-offset: 2px;
}
.timing {
  margin: 0.5rem 0;
  color: var(--sub);
}
#steps {
  padding-left: 1.7rem;
}
#steps > li {
  padding: 0.65rem 1rem;
  margin: 0.65rem 0;
  background: var(--wash);
  border-left: 3px solid #9dbab0;
  overflow-wrap: anywhere;
}
#steps p {
  white-space: pre-line;
  margin: 0.3rem 0;
}
details {
  margin: 0.5rem 0;
}
summary {
  cursor: pointer;
  color: var(--accent);
}
.pass {
  color: var(--accent);
}
.fail {
  color: var(--warm);
}
.scores {
  display: flex;
  gap: 0.7rem;
  flex-wrap: wrap;
  margin: 0.45rem 0;
}
.scores span {
  padding: 0.3rem 0.5rem;
  border: 1px solid var(--line);
  border-radius: 0.25rem;
}
canvas {
  width: 100%;
  max-width: 710px;
  height: 180px;
  display: block;
  margin: 0.65rem 0;
}
.curvebox {
  max-width: 710px;
}
code {
  font-size: 0.84rem;
  overflow-wrap: anywhere;
}
p {
  line-height: 1.45;
}
#instruction {
  font-size: 1.1rem;
}
footer {
  padding: 0.5rem 0 1.5rem;
  color: var(--sub);
}
@media (max-width: 820px) {
  .grid {
    display: block;
  }
  main {
    padding: 0.8rem;
  }
  .filters label {
    min-width: 8rem;
  }
  section {
    padding: 1rem;
  }
}
</style></head><body>
<header><div><h1>Post-training study explorer</h1><p id="study"></p><p>Replay recorded model decisions in four synthetic domains. Inspect task outcomes, tool responses, and verifier scores.</p><p id="provenance"></p></div></header>
<main><section aria-label="Benchmark filters" class="filters"><label>Domain<select id="domain"></select></label><label>Task family<select id="family"></select></label></section>
<div class="grid"><div><section><h2>Verified task success</h2><div class="scroll"><table><thead><tr><th>Model</th><th>Successful</th><th>Rate</th><th>95% interval</th></tr></thead><tbody id="summary"></tbody></table></div><p class="detail">Wilson intervals over the selected held-out scenarios. Choose a model to inspect its run.</p></section>
<section><h2>Training history</h2><div id="learning"></div></section></div>
<section><h2>Episode inspector</h2><div class="filters"><label>Model<select id="model"></select></label><label>Outcome<select id="status"><option value="">All outcomes</option><option value="pass">Success</option><option value="fail">Failure</option></select></label></div><p><label>Held-out scenario<select id="episode"></select></label></p><div id="trace" aria-live="polite"></div></section></div>
<footer><span id="stamp"></span></footer></main><noscript>Enable JavaScript to inspect the embedded study results.</noscript>
<script id="study-data" type="application/json">__STUDY_JSON__</script>
<script>
"use strict";
const data = JSON.parse(document.getElementById("study-data").textContent);
const $ = (id) => document.getElementById(id);
function node(tag, value, cls) {
  const n = document.createElement(tag);
  if (value !== undefined) n.textContent = value;
  if (cls) n.className = cls;
  return n;
}
function option(select, value, label) {
  const o = node("option", label);
  o.value = value;
  select.append(o);
}
function link(label, href) {
  const a = node("a", label);
  a.href = href;
  return a;
}
function row(parent, values) {
  const tr = node("tr");
  for (const v of values) {
    const td = node("td");
    if (v instanceof Node) td.append(v);
    else td.textContent = v;
    tr.append(td);
  }
  parent.append(tr);
  return tr;
}
const pct = (x) => (100 * x).toFixed(1) + "%";
function interval(k, n) {
  const z = 1.96,
    p = k / n,
    b = 1 + (z * z) / n,
    c = (p + (z * z) / (2 * n)) / b,
    d = (z * Math.sqrt((p * (1 - p) + (z * z) / (4 * n)) / n)) / b;
  return pct(Math.max(0, c - d)) + " – " + pct(Math.min(1, c + d));
}
const models = data.models,
  model = () => models[$("model").selectedIndex];
const match = (e) =>
  (!$("domain").value || e.domain === $("domain").value) &&
  (!$("family").value || e.family === $("family").value);
function fillFilter(id, values, label) {
  const control = $(id),
    old = control.value;
  control.replaceChildren();
  option(control, "", label);
  for (const v of [...new Set(values)].sort()) option(control, v, v);
  if ([...control.options].some((o) => o.value === old)) control.value = old;
}
function compare() {
  const body = $("summary");
  body.replaceChildren();
  for (const [i, m] of models.entries()) {
    const rows = m.episodes.filter(match),
      k = rows.filter((r) => r.outcome.success).length,
      n = rows.length;
    const b = node("button", m.name);
    b.onclick = () => {
      $("model").selectedIndex = i;
      refresh();
    };
    const tr = row(body, [
      b,
      k + " / " + n,
      n ? pct(k / n) : "—",
      n ? interval(k, n) : "—",
    ]);
    if (m === model()) tr.className = "selected";
  }
}
function graph(parent, series, key) {
  const points = series.filter((p) => Number.isFinite(p[key]));
  if (!points.length) return;
  const title = key === "reward" ? "Mean sampled reward" : "Optimization loss";
  parent.append(node("h3", title));
  const c = node("canvas");
  c.width = 720;
  c.height = 220;
  c.setAttribute("role", "img");
  c.setAttribute(
    "aria-label",
    title + " by training iteration. Values appear in the table below.",
  );
  parent.append(c);
  const ctx = c.getContext("2d");
  if (!ctx) return;
  const low = Math.min(...points.map((p) => p[key])),
    high = Math.max(...points.map((p) => p[key])),
    dx = Math.max(1, points.at(-1).step - points[0].step);
  const x = (s) => 65 + (620 * (s - points[0].step)) / dx,
    y = (v) => (high === low ? 100 : 180 - (155 * (v - low)) / (high - low));
  ctx.font = "15px system-ui";
  ctx.fillStyle = "#475c5c";
  ctx.strokeStyle = "#d1dcd6";
  for (const v of [...new Set([low, high])]) {
    ctx.beginPath();
    ctx.moveTo(60, y(v));
    ctx.lineTo(687, y(v));
    ctx.stroke();
    ctx.fillText(v.toPrecision(3), 0, y(v) + 5);
  }
  ctx.fillText("Step " + points[0].step, 60, 209);
  ctx.textAlign = "right";
  ctx.fillText(String(points.at(-1).step), 687, 209);
  ctx.strokeStyle = "#136c62";
  ctx.lineWidth = 3;
  ctx.beginPath();
  points.forEach((p, i) =>
    i ? ctx.lineTo(x(p.step), y(p[key])) : ctx.moveTo(x(p.step), y(p[key])),
  );
  ctx.stroke();
}
function training() {
  const box = $("learning"),
    m = model();
  box.replaceChildren();
  if (!m.curve.length) {
    box.append(
      node(
        "p",
        m.name +
          " uses the base weights. No optimizer steps were run for this arm.",
      ),
    );
    return;
  }
  box.append(
    node("p", m.name + " · training seed " + m.seed),
    link("Run record", m.run),
    document.createTextNode(" · "),
    link("Curve data", m.curve_source),
  );
  graph(box, m.curve, "loss");
  graph(box, m.curve, "reward");
  const details = node("details"),
    table = node("table"),
    head = node("thead"),
    tr = node("tr"),
    body = node("tbody");
  const reward = m.curve.some((p) => p.reward !== undefined);
  for (const label of ["Step", "Loss", ...(reward ? ["Reward"] : [])])
    tr.append(node("th", label));
  head.append(tr);
  table.append(head, body);
  for (const p of m.curve)
    row(body, [
      p.step,
      p.loss.toPrecision(4),
      ...(reward ? [p.reward.toPrecision(4)] : []),
    ]);
  details.append(node("summary", reward ? "Inspect rollout groups" : "Inspect optimizer steps"), table);
  box.append(details);
}
function trace() {
  const box = $("trace");
  box.replaceChildren();
  const opt = $("episode").selectedOptions[0];
  if (!opt) {
    box.append(node("p", "No episodes match these filters."));
    return;
  }
  const m = model(),
    e = m.episodes[Number(opt.value)],
    result = e.outcome;
  const s = node(
    "p",
    result.success ? "Verified success" : "Unsuccessful",
    result.success ? "pass" : "fail",
  );
  box.append(
    s,
    node(
      "p",
      "Source group " +
        e.group +
        " · " +
        e.tokens +
        " input tokens · " +
        e.seconds.toFixed(3) +
        " s inference",
      "timing",
    ),
    link("Evaluation record", m.evaluation),
  );
  if (e.steps.length)
    box.append(node("p", data.observations[e.steps[0][0]].instruction));
  const list = node("ol");
  list.id = "steps";
  for (const [idx, action] of e.steps) {
    const o = data.observations[idx],
      li = node("li");
    li.append(
      node("p", o.context),
      node("strong", action === null ? "Invalid action" : o.actions[action]),
    );
    const d = node("details"),
      ul = node("ul");
    for (const a of o.actions) ul.append(node("li", a));
    d.append(node("summary", "Available actions"), ul);
    li.append(d);
    list.append(li);
  }
  box.append(list, node("h3", "Reward " + result.reward.toFixed(3)));
  const parts = node("div", undefined, "scores");
  for (const [k, v] of Object.entries(result.components))
    parts.append(node("span", k.replaceAll("_", " ") + "  " + v));
  box.append(parts, node("p", "Termination · " + e.termination, "detail"));
  if (result.violations.length)
    box.append(
      node("p", "Violations · " + result.violations.join(", "), "fail"),
    );
}
function episodes() {
  const sel = $("episode"),
    old = sel.selectedOptions[0]?.textContent;
  sel.replaceChildren();
  model().episodes.forEach((e, i) => {
    if (
      match(e) &&
      (!$("status").value ||
        e.outcome.success === ($("status").value === "pass"))
    )
      option(sel, String(i), e.id + " · " + e.family);
  });
  const previous = [...sel.options].find((o) => o.textContent === old);
  if (previous) previous.selected = true;
  trace();
}
function refresh() {
  compare();
  training();
  episodes();
}
function families() {
  const d = $("domain").value;
  fillFilter(
    "family",
    models[0].episodes.filter((e) => !d || e.domain === d).map((e) => e.family),
    "All task families",
  );
  refresh();
}
$("study").textContent =
  data.base + " · " + models.length + " evaluated model configurations";
$("provenance").append(
  link("Frozen manifest", data.manifest),
  document.createTextNode(" · "),
  link("Model registry", data.registry),
);
if (data.demo) {
  $("provenance").append(
    document.createTextNode(" · "),
    link("Benchmark metrics", "./evidence/metrics.json"),
    document.createTextNode(" · "),
    link("Benchmark figure (PDF)", "./benchmark-summary.pdf"),
    document.createTextNode(" · "),
    link("Attribution", "./NOTICE.md"),
    document.createTextNode(" · "),
    link("Rights notice", "./LICENSE.txt"),
  );
}
$("stamp").append(
  document.createTextNode("Base revision "),
  node("code", data.revision),
  document.createTextNode(" · Manifest SHA-256 "),
  node("code", data.digest),
);
models.forEach((m, i) => option($("model"), String(i), m.name));
const first = models.findIndex((m) => m.name === "sft");
if (first >= 0) $("model").selectedIndex = first;
fillFilter(
  "domain",
  models[0].episodes.map((e) => e.domain),
  "All domains",
);
families();
$("domain").onchange = families;
$("family").onchange = refresh;
$("model").onchange = refresh;
$("status").onchange = episodes;
$("episode").onchange = trace;
</script></body></html>"""


if __name__ == "__main__":
    main()
