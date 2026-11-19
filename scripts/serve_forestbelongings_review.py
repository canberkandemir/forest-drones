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

from forestpersons.forestbelongings_review import ReviewStore, load_review_cases


HTML = r"""<!doctype html><html><head><meta charset="utf-8"><title>Phase 10C review</title>
<style>body{font:15px system-ui;background:#161616;color:#eee;margin:20px}button,textarea{font:inherit}
#image{max-width:100%;border:1px solid #555}.labels{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}
button{padding:8px 12px}.selected{outline:3px solid #ffd400}textarea{width:100%;height:70px}
.bar{display:flex;justify-content:space-between;align-items:center}.meta{white-space:pre-wrap;color:#bbb}</style></head>
<body><div class="bar"><h2>ForestBelongings Phase 10C review</h2><b id="progress"></b></div>
<div><button onclick="move(-1)">Previous</button> <button onclick="move(1)">Next</button></div>
<p class="meta" id="meta"></p><img id="image"><div class="labels" id="labels"></div>
<textarea id="notes" placeholder="Reviewer notes (optional)"></textarea><p><button onclick="save()">Save review</button> <span id="status"></span></p>
<script>
const labels=['confirmed_person','confirmed_belonging_false_positive','other_confirmed_false_positive','ambiguous','ignore_crowd'];
let cases=[],reviews={},index=0,selected='';
async function init(){cases=await (await fetch('/api/cases')).json();reviews=await (await fetch('/api/reviews')).json();render()}
function drawLabels(){document.getElementById('labels').innerHTML=labels.map(x=>`<button class="${selected===x?'selected':''}" onclick="pick('${x}')">${x}</button>`).join('')}
function render(){let c=cases[index],r=reviews[c.detection_id];selected=r?r.label:'';document.getElementById('image').src='/'+c.review_image;
 document.getElementById('meta').textContent=`Case ${index+1}/${cases.length} | ${c.detection_id}\nmodel=${c.model_id} image=${c.image_id} score=${c.score.toFixed(4)} belonging=${c.belonging_category} overlap=${c.belonging_overlap_iou.toFixed(4)}\nHELD-OUT: qualitative/evaluation review only; never filter training/calibration.`;
 document.getElementById('notes').value=r?r.notes:'';drawLabels();
 document.getElementById('progress').textContent=`Reviewed ${Object.keys(reviews).length}/${cases.length}`;document.getElementById('status').textContent=r?'Saved':''}
function pick(x){selected=x;drawLabels();document.getElementById('status').textContent='Unsaved'} function move(d){index=(index+d+cases.length)%cases.length;render()}
async function save(){if(!selected){alert('Select a label');return}let c=cases[index];let response=await fetch('/api/review',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({detection_id:c.detection_id,label:selected,notes:document.getElementById('notes').value})});
 let body=await response.json();if(!response.ok){alert(body.error);return}reviews[c.detection_id]=body;document.getElementById('status').textContent='Saved';render()}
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
            if urlparse(self.path).path != "/api/review": self.send_error(HTTPStatus.NOT_FOUND); return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                incoming = json.loads(self.rfile.read(length))
                incoming["reviewer"] = reviewer
                incoming["timestamp"] = datetime.now(timezone.utc).isoformat()
                saved = store.save_one(incoming)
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
