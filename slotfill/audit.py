"""Local page for checking labels against the original PDF.
Usage: python -m slotfill.audit test|recheck|train   then open http://localhost:8765"""
import json
import random
import sys
from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote

from slotfill.data import OUT, read_json, read_jsonl
from slotfill.schema import FIELDS, value_ok

SETS = {"test": ("test_unlocked.jsonl", None), "recheck": ("test_unlocked.jsonl", 30), "train": ("train.jsonl", 50)}


def parse_form(form):
    """Form -> (gold, errors). Alternatives are separated by ||, empty means the field is absent."""
    gold, errors = {}, []
    for f in FIELDS:
        gold[f] = [v.strip() for v in form.get(f, [""])[0].split("||") if v.strip()]
        errors += [f"{f}: bad value {v!r}" for v in gold[f] if not value_ok(f, v)]
    return gold, errors


def agreement(a, b):
    """Share of fields given the same answer in both passes."""
    same = [a[i]["gold"][f] == b[i]["gold"][f] for i in b for f in FIELDS]
    return sum(same) / len(same)


def page(row, done, n, errors=(), gold=None):
    gold = gold or row["gold"]
    inputs = "".join(
        f'<label for="{f}">{f}</label><input id="{f}" name="{f}" value="{escape(" || ".join(gold[f]), True)}">'
        for f in FIELDS)
    err = "".join(f'<p role="alert" style="color:#b00020">{escape(e)}</p>' for e in errors)
    return f"""<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>Check labels</title>
<style>body{{display:flex;margin:0;height:100vh;font:16px system-ui}}iframe{{flex:2;border:0}}
form{{flex:1;padding:1rem;overflow:auto}}label,input,button{{display:block;width:95%;font:inherit}}
input{{margin:0 0 .6rem;padding:.3rem}}button{{padding:.6rem}}</style>
<iframe src="/pdf/{quote(row['id'])}" title="Invoice PDF"></iframe>
<form method="post"><p>{done} of {n} checked. Leave a field empty if it is not on the invoice; separate accepted alternatives with ||</p>{err}
<input type="hidden" name="id" value="{escape(row['id'], True)}">{inputs}
<label for="note">reason for any change</label><input id="note" name="note"><button>Save and next</button></form></html>"""


def main(name):
    file, sample = SETS[name]
    rows = read_jsonl(OUT / file)
    if sample:
        rows = random.Random(99).sample(rows, sample)
    by_id, path = {r["id"]: r for r in rows}, Path(f"data/audit/{name}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = read_json(path) if path.exists() else {}

    class Handler(BaseHTTPRequestHandler):
        def send(self, body, kind="text/html; charset=utf-8", code=200):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.end_headers()
            self.wfile.write(body)

        def form(self, errors=(), gold=None, row=None):
            row = row or next((r for r in rows if r["id"] not in saved), None)
            self.send(page(row, len(saved), len(rows), errors, gold).encode() if row
                      else b"<h1>All checked. You can stop the server.</h1>")

        def do_GET(self):
            doc = self.path.removeprefix("/pdf/")
            if self.path == "/":
                self.form()
            elif doc in by_id:
                self.send(Path(f"data/docile/pdfs/{doc}.pdf").read_bytes(), "application/pdf")
            else:
                self.send(b"not found", code=404)

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"])).decode()
            form = parse_qs(body, keep_blank_values=True)
            row = by_id.get(form.get("id", [""])[0])
            if row is None:
                return self.send(b"unknown invoice", code=400)
            gold, errors = parse_form(form)
            note = form.get("note", [""])[0].strip()
            if gold != row["gold"] and not note:
                errors.append("note: give a reason for the change")
            if errors:
                return self.form(errors, gold, row)
            saved[row["id"]] = {"gold": gold, "original": row["gold"], "note": note}
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(saved, indent=1, ensure_ascii=False))
            tmp.replace(path)
            self.form()

        def log_message(self, *args):
            pass

    print(f"{len(saved)} of {len(rows)} checked. Open http://localhost:8765 (Ctrl+C to stop)")
    HTTPServer(("127.0.0.1", 8765), Handler).serve_forever()


if __name__ == "__main__":
    if sys.argv[1] == "report":
        first, second = read_json("data/audit/test.json"), read_json("data/audit/recheck.json")
        train = read_json("data/audit/train.json")
        wrong = sum(v["gold"][f] != v["original"][f] for v in train.values() for f in FIELDS)
        print(f"recheck agreement {agreement(first, second):.1%}")
        print(f"training label error rate {wrong / (len(train) * len(FIELDS)):.1%}")
    else:
        main(sys.argv[1])
