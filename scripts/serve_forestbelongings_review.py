#!/usr/bin/env python3
"""Serve the local Phase 10C review package with atomic save/resume support."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from forestpersons.forestbelongings_review import (
    ReviewStore,
    build_bulk_reviews,
    load_review_cases,
)


HTML = r"""<!doctype html><html><head><meta charset="utf-8"><title>ForestBelongings review</title>
<style>body{font:15px system-ui;background:#161616;color:#eee;margin:20px}button,textarea{font:inherit}
#image{max-width:100%;border:1px solid #555}.labels{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}
button{padding:8px 12px}.selected{outline:3px solid #ffd400}textarea{width:100%;height:70px}
.bar{display:flex;justify-content:space-between;align-items:center}.meta{white-space:pre-wrap;color:#bbb}</style></head>
<body><div class="bar"><h2>ForestBelongings candidate review</h2><b id="progress"></b></div>
<div><button onclick="move(-1)">Previous</button> <button onclick="move(1)">Next</button>
 <label><input id="casecheck" type="checkbox" onchange="toggleCurrent()"> Select current</label></div>
<p class="meta" id="meta"></p><img id="image"><div class="labels" id="labels"></div>
<textarea id="notes" placeholder="Reviewer notes (optional)"></textarea><p><button onclick="save()">Save review</button> <span id="status"></span></p>
<hr><h3>Bulk review</h3><p>Bulk labels record one user decision for the selected set; they do not claim individual visual verification.</p>
<p><button onclick="selectAll()">Select All</button> <button onclick="selectUnreviewed()">Select Unreviewed</button> <button onclick="clearSelection()">Clear</button> <b id="selection"></b></p>
<p><select id="bulklabel"><option value="confirmed_belonging_false_positive">confirmed_belonging_false_positive</option><option value="other_confirmed_false_positive">other_confirmed_false_positive</option><option value="ambiguous">ambiguous</option></select>
 <button onclick="bulkSave()">Apply label to selected</button></p>
<script>
const labels=['confirmed_person','confirmed_belonging_false_positive','other_confirmed_false_positive','ambiguous','ignore_crowd'];
let cases=[],reviews={},index=0,selected='',selectedCases=new Set();
async function init(){cases=await (await fetch('/api/cases')).json();reviews=await (await fetch('/api/reviews')).json();render()}
function drawLabels(){document.getElementById('labels').innerHTML=labels.map(x=>`<button class="${selected===x?'selected':''}" onclick="pick('${x}')">${x}</button>`).join('')}
function render(){let c=cases[index],r=reviews[c.detection_id];selected=r?r.label:'';document.getElementById('image').src='/'+c.review_image;
 let provenance=c.phase10d_partition ? `partition=${c.phase10d_partition}; automatic suggestion is NOT a human label` : 'HELD-OUT: qualitative/evaluation review only; never filter training/calibration';
 document.getElementById('meta').textContent=`Case ${index+1}/${cases.length} | ${c.detection_id}\nmodel=${c.model_id} image=${c.image_id} score=${c.score.toFixed(4)} belonging=${c.belonging_category||'none'} overlap=${(c.belonging_overlap_iou||0).toFixed(4)}\n${provenance}`;
 document.getElementById('notes').value=r?r.notes:'';drawLabels();
 document.getElementById('casecheck').checked=selectedCases.has(c.detection_id);updateSelection();
 document.getElementById('progress').textContent=`Reviewed ${Object.keys(reviews).length}/${cases.length}`;document.getElementById('status').textContent=r?`Saved (${r.method})`:''}
function pick(x){selected=x;drawLabels();document.getElementById('status').textContent='Unsaved'} function move(d){index=(index+d+cases.length)%cases.length;render()}
function updateSelection(){document.getElementById('selection').textContent=`Selected ${selectedCases.size}/${cases.length}`}
function toggleCurrent(){let id=cases[index].detection_id;if(document.getElementById('casecheck').checked)selectedCases.add(id);else selectedCases.delete(id);updateSelection()}
function selectAll(){selectedCases=new Set(cases.map(c=>c.detection_id));render()} function selectUnreviewed(){selectedCases=new Set(cases.filter(c=>!reviews[c.detection_id]).map(c=>c.detection_id));render()} function clearSelection(){selectedCases.clear();render()}
async function save(){if(!selected){alert('Select a label');return}let c=cases[index],overwrite=false;if(reviews[c.detection_id]){overwrite=confirm('This case already has a human review. Confirm replacing it with this individual correction.');if(!overwrite)return}let response=await fetch('/api/review',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({detection_id:c.detection_id,label:selected,notes:document.getElementById('notes').value,allow_overwrite:overwrite})});
 let body=await response.json();if(!response.ok){alert(body.error);return}reviews[c.detection_id]=body;document.getElementById('status').textContent='Saved';render()}
async function bulkSave(){if(!selectedCases.size){alert('Select at least one case');return}let label=document.getElementById('bulklabel').value,n=selectedCases.size;if(!confirm(`Apply ${label} to ${n} selected cases as ONE bulk decision? Existing reviews will not be overwritten. This does not claim individual visual verification.`))return;
 let response=await fetch('/api/reviews/bulk',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({detection_ids:[...selectedCases],label:label,notes:'User-applied bulk review decision',confirmed:true})});let body=await response.json();if(!response.ok){alert(body.error);return}for(let r of body.reviews)reviews[r.detection_id]=r;selectedCases.clear();render();alert(`Saved ${body.reviews.length} new bulk reviews; preserved ${body.preserved_existing} existing identical reviews.`)}
init();</script></body></html>"""


def make_handler(package_dir: Path, reviewer: str):
    cases = load_review_cases(package_dir / "cases.json")
    store = ReviewStore(package_dir / "reviews.json", [case["detection_id"] for case in cases])

    class Handler(BaseHTTPRequestHandler):
        def _json(self, payload, status=HTTPStatus.OK):
            encoded = json.dumps(payload).encode()
            self.send_response(status); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded))); self.end_headers(); self.wfile.write(encoded)

        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            if path == "/":
                encoded = HTML.encode(); self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(encoded))); self.end_headers(); self.wfile.write(encoded); return
            if path == "/api/cases": self._json(cases); return
            if path == "/api/reviews": self._json(store.load()); return
            if path.startswith("/images/"):
                requested = (package_dir / path.lstrip("/")).resolve()
                image_root = (package_dir / "images").resolve()
                if requested.parent != image_root or not requested.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND); return
                data = requested.read_bytes(); self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg"); self.send_header("Content-Length", str(len(data)))
                self.end_headers(); self.wfile.write(data); return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self):
            path = urlparse(self.path).path
            if path not in {"/api/review", "/api/reviews/bulk"}:
                self.send_error(HTTPStatus.NOT_FOUND); return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                incoming = json.loads(self.rfile.read(length))
                timestamp = datetime.now(timezone.utc).isoformat()
                if path == "/api/reviews/bulk":
                    if incoming.get("confirmed") is not True:
                        raise ValueError("bulk review requires explicit confirmation")
                    bulk = build_bulk_reviews(
                        incoming.get("detection_ids", []), label=str(incoming.get("label", "")),
                        reviewer=reviewer, timestamp=timestamp,
                        notes=str(incoming.get("notes", "")),
                    )
                    existing = store.load()
                    preserved = sum(
                        review["detection_id"] in existing
                        and existing[review["detection_id"]]["label"] == review["label"]
                        for review in bulk
                    )
                    saved = store.save_many(
                        bulk, allow_overwrite=False, preserve_identical=True
                    )
                    self._json({"reviews": saved, "preserved_existing": preserved}); return
                incoming["reviewer"] = reviewer
                incoming["timestamp"] = timestamp
                overwrite = incoming.pop("allow_overwrite", False) is True
                incoming["method"] = "individual_correction" if overwrite else "individual"
                saved = store.save_one(incoming, allow_overwrite=overwrite)
            except (ValueError, json.JSONDecodeError) as error:
                self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST); return
            self._json(saved)

        def log_message(self, format, *args):
            return

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not args.reviewer.strip():
        raise ValueError("--reviewer must be non-empty")
    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.package_dir, args.reviewer.strip()))
    print(f"Review interface: http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nReview server stopped; saved reviews are unchanged.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
