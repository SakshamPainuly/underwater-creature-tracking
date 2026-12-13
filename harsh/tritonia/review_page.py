"""The self-contained HTML review page used by review.py (one file per split, images embedded).

Open it in any browser, no server needed. Keys: Y = slug, N = not a slug, U = unsure, arrows/J/K = move.
Decisions are kept in the browser while you work and saved with "Download decisions" as JSON,
which `review.py apply` reads. Nothing is sent anywhere.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

from common import load_json, safe

TITLES = {
    "val": "Validation videos: are these missed slugs?",
    "test": "Test videos: are these missed slugs?",
    "train": "Training videos: are these pseudo-labels slugs?",
}
HELP = {
    "val": "Each row is a track the models found where nobody clicked a slug. Yellow box = the detection.",
    "test": "Each row is a track the models found where nobody clicked a slug. Yellow box = the detection.",
    "train": "Each row is a track the first model labelled by itself. Only tracks you mark Slug stay in training.",
}

CSS = """
:root{--bg:#f7f7f5;--panel:#fff;--fg:#1d1d1b;--muted:#6b6b66;--line:#e2e2dc;--ok:#1f7a3f;--bad:#b3261e;--warn:#9a6700;--focus:#2457c5}
@media (prefers-color-scheme: dark){:root{--bg:#18181a;--panel:#232326;--fg:#ececea;--muted:#a3a39e;--line:#38383c;--ok:#5cc184;--bad:#f2817a;--warn:#e0b54a;--focus:#7aa2ff}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,-apple-system,Segoe UI,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--line);padding:12px 16px}
h1{font-size:18px;margin:0 0 4px}
.help{color:var(--muted);font-size:13px;margin:0 0 8px}
.bar{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.prog{flex:1 1 200px;height:8px;background:var(--line);border-radius:4px;overflow:hidden;min-width:120px}
.prog i{display:block;height:100%;background:var(--ok);width:0}
.count{font-variant-numeric:tabular-nums;font-size:13px;color:var(--muted)}
button,label.btn{font:inherit;font-size:13px;padding:6px 10px;border:1px solid var(--line);background:var(--panel);color:var(--fg);border-radius:6px;cursor:pointer}
button:hover,label.btn:hover{border-color:var(--muted)}
main{padding:12px 16px 80px;max-width:1200px;margin:0 auto}
.item{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px;margin:0 0 10px;scroll-margin-top:120px}
.item.cur{outline:2px solid var(--focus);outline-offset:1px}
.item[data-d=slug]{border-left:6px solid var(--ok)}
.item[data-d=not]{border-left:6px solid var(--bad)}
.item[data-d=unsure]{border-left:6px solid var(--warn)}
.meta{display:flex;gap:12px;flex-wrap:wrap;font-size:12px;color:var(--muted);margin-bottom:6px}
.meta b{color:var(--fg);font-weight:600}
.pics{display:flex;gap:6px;flex-wrap:wrap;align-items:flex-start}
.pics figure{margin:0;text-align:center;font-size:11px;color:var(--muted)}
.pics img{display:block;border-radius:4px;background:#333}
.pics img.c{width:128px;height:128px;image-rendering:auto}
.pics img.w{width:240px;height:auto;cursor:zoom-in}
.pics img.w.big{width:min(960px,100%)}
.acts{display:flex;gap:6px;margin-top:8px;flex-wrap:wrap}
.acts button[aria-pressed=true][data-v=slug]{background:var(--ok);color:#fff;border-color:var(--ok)}
.acts button[aria-pressed=true][data-v=not]{background:var(--bad);color:#fff;border-color:var(--bad)}
.acts button[aria-pressed=true][data-v=unsure]{background:var(--warn);color:#fff;border-color:var(--warn)}
.hide-done .item[data-d]{display:none}
kbd{font:12px ui-monospace,monospace;border:1px solid var(--line);border-bottom-width:2px;border-radius:4px;padding:0 4px}
@media (max-width:600px){.pics img.c{width:96px;height:96px}.pics img.w{width:100%}}
"""

JS = r"""
(function(){
  var PAGE = document.body.dataset.page, KEY = 'slug-review:' + PAGE;
  var items = Array.prototype.slice.call(document.querySelectorAll('.item'));
  var dec = {};
  try { dec = JSON.parse(localStorage.getItem(KEY) || '{}') || {}; } catch (e) { dec = {}; }
  var cur = 0;
  function save(){ try { localStorage.setItem(KEY, JSON.stringify(dec)); } catch (e) {} }
  function paint(el){
    var v = dec[el.dataset.id];
    if (v) el.setAttribute('data-d', v); else el.removeAttribute('data-d');
    el.querySelectorAll('.acts button[data-v]').forEach(function(b){ b.setAttribute('aria-pressed', b.dataset.v === v ? 'true' : 'false'); });
  }
  function progress(){
    var n = items.filter(function(el){ return dec[el.dataset.id]; }).length;
    document.getElementById('bar').style.width = (100 * n / Math.max(items.length, 1)) + '%';
    var c = {slug:0, not:0, unsure:0};
    items.forEach(function(el){ var v = dec[el.dataset.id]; if (v) c[v]++; });
    document.getElementById('count').textContent = n + ' / ' + items.length + ' reviewed  (slug ' + c.slug + ', not ' + c.not + ', unsure ' + c.unsure + ')';
  }
  function visible(){ return items.filter(function(el){ return el.offsetParent !== null; }); }
  function focus(i, scroll){
    var vis = visible(); if (!vis.length) return;
    cur = Math.max(0, Math.min(vis.length - 1, i));
    items.forEach(function(el){ el.classList.remove('cur'); });
    vis[cur].classList.add('cur');
    if (scroll !== false) vis[cur].scrollIntoView({block: 'nearest', behavior: 'smooth'});
  }
  function decide(el, v){
    if (dec[el.dataset.id] === v) delete dec[el.dataset.id]; else dec[el.dataset.id] = v;
    save(); paint(el); progress();
  }
  items.forEach(function(el, i){
    paint(el);
    el.addEventListener('click', function(ev){
      var b = ev.target.closest('button[data-v]');
      if (b) { decide(el, b.dataset.v); return; }
      var w = ev.target.closest('img.w');
      if (w) { w.classList.toggle('big'); return; }
      focus(visible().indexOf(el), false);
    });
  });
  document.addEventListener('keydown', function(ev){
    if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
    var vis = visible(), el = vis[cur]; var k = ev.key.toLowerCase();
    var map = {y:'slug', '1':'slug', n:'not', '2':'not', u:'unsure', '3':'unsure'};
    if (map[k] && el) {
      ev.preventDefault(); decide(el, map[k]);
      var hiding = document.body.classList.contains('hide-done');
      focus(hiding ? visible().indexOf(el) + (visible().indexOf(el) < 0 ? cur : 0) : cur + 1);
    } else if (k === 'arrowdown' || k === 'j') { ev.preventDefault(); focus(cur + 1); }
    else if (k === 'arrowup' || k === 'k') { ev.preventDefault(); focus(cur - 1); }
    else if (k === 'z' && el) { var w = el.querySelector('img.w'); if (w) w.classList.toggle('big'); }
  });
  document.getElementById('hide').addEventListener('click', function(){
    document.body.classList.toggle('hide-done');
    this.textContent = document.body.classList.contains('hide-done') ? 'Show all' : 'Hide reviewed';
    focus(0);
  });
  document.getElementById('dl').addEventListener('click', function(){
    var out = {page: PAGE, saved_at: new Date().toISOString(), n_items: items.length, decisions: dec};
    var a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: 'application/json'}));
    a.download = 'review_decisions_' + PAGE + '.json';
    document.body.appendChild(a); a.click(); a.remove();
  });
  document.getElementById('load').addEventListener('change', function(){
    var f = this.files[0]; if (!f) return;
    var r = new FileReader();
    r.onload = function(){
      try {
        var d = JSON.parse(r.result); d = d.decisions || d;
        Object.keys(d).forEach(function(k){ if (['slug','not','unsure'].indexOf(d[k]) >= 0) dec[k] = d[k]; });
        save(); items.forEach(paint); progress();
      } catch (e) { alert('Could not read that file: ' + e.message); }
    };
    r.readAsText(f);
  });
  progress(); focus(0, false);
})();
"""


def _item_html(it: dict, thumbs: dict) -> str:
    e = html.escape
    srcs = ", ".join(it["sources"])
    what = (f"<span><b>{it['n_fp']}</b> unmatched detections</span><span>models: {e(srcs)}</span>"
            if it["kind"] == "false_alarm" else f"<span><b>{it['n_fp']}</b> pseudo points</span>")
    figs = []
    for (f, _, _), b64 in zip(it["show"], thumbs.get("close", [])):
        figs.append(f'<figure><img class="c" alt="close-up, frame {int(f)}" src="data:image/jpeg;base64,{b64}">'
                    f'F# {int(f)}</figure>')
    if thumbs.get("context"):
        figs.append(f'<figure><img class="w" alt="whole frame {thumbs.get("context_frame", "")}" '
                    f'src="data:image/jpeg;base64,{thumbs["context"]}">whole frame (click to enlarge)</figure>')
    if not figs:
        figs.append("<figure>no frames could be read for this item</figure>")
    return (f'<section class="item" data-id="{e(it["id"])}">'
            f'<div class="meta"><span><b>{e(it["day"])}</b></span>{what}<span>{e(it["id"])}</span></div>'
            f'<div class="pics">{"".join(figs)}</div>'
            '<div class="acts"><button data-v="slug" aria-pressed="false">Slug <kbd>Y</kbd></button>'
            '<button data-v="not" aria-pressed="false">Not a slug <kbd>N</kbd></button>'
            '<button data-v="unsure" aria-pressed="false">Unsure <kbd>U</kbd></button></div></section>')


def write_page(path: Path, page: str, items: list[dict], thumbs_dir: Path) -> Path:
    """Write one review page for `items` with images from thumbs_dir/<item>.json."""
    body = "".join(_item_html(it, load_json(Path(thumbs_dir) / f"{safe(it['id'])}.json", {}) or {}) for it in items)
    title = TITLES.get(page, f"Review: {page}")
    doc = (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
           f'<meta name="viewport" content="width=device-width,initial-scale=1">'
           f'<title>Slug review {html.escape(page)}</title><style>{CSS}</style></head>'
           f'<body data-page="{html.escape(page)}"><header><h1>{html.escape(title)}</h1>'
           f'<p class="help">{html.escape(HELP.get(page, ""))} Keys: <kbd>Y</kbd> slug, <kbd>N</kbd> not, '
           '<kbd>U</kbd> unsure, <kbd>↑</kbd><kbd>↓</kbd> move, <kbd>Z</kbd> enlarge. Work is kept in this browser; '
           'download the decisions when done.</p>'
           '<div class="bar"><div class="prog"><i id="bar"></i></div><span class="count" id="count"></span>'
           '<button id="hide" type="button">Hide reviewed</button>'
           '<label class="btn">Load decisions<input id="load" type="file" accept=".json" hidden></label>'
           '<button id="dl" type="button">Download decisions</button></div></header>'
           f'<main>{body}</main><script>{JS}</script>'
           f'<script type="application/json" id="items">{json.dumps([it["id"] for it in items])}</script>'
           '</body></html>')
    Path(path).write_text(doc)
    return Path(path)
