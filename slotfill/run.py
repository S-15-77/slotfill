"""Send invoices to an OpenAI-compatible server (Ollama or vLLM) and save raw outputs and timings."""
import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from slotfill.data import read_jsonl, target
from slotfill.schema import FIELDS, JSON_SCHEMA

SHORT = "Extract the invoice fields as JSON with these keys: " + ", ".join(FIELDS) + ". Use null when a field is absent."

FULL = """You extract fields from the OCR text of one invoice. Reply with one JSON object and nothing else.
The object must have exactly these keys. Each value is a string, or null if the invoice does not show it.

vendor_name: company issuing the invoice
customer_name: person and/or company being billed, as printed in the billing address
invoice_number: the invoice's own number
order_number: order, contract or purchase order number
issue_date: invoice date, as YYYY-MM-DD
due_date: payment due date, as YYYY-MM-DD
net_amount: total before tax
tax_amount: total tax
total_amount: total including tax
amount_due: amount still to be paid

Rules:
- Copy names and numbers as printed, on one line. Never guess or calculate a value that is not printed.
- Read numeric dates as month first. Two-digit years 00-49 are 20xx and 50-99 are 19xx.
- If a date has no full day, month and year, use null. Do not work out due dates from payment terms.
- Write amounts with two decimals and no currency symbol or thousands separator, for example 1234.56.
- Amounts marked CR, in parentheses or with a minus sign are negative, for example -50.00."""


def pick_examples(train, n, max_chars=1500, seed=7):
    short = [r for r in train if len(r["text"]) <= max_chars]
    out, clusters = [], set()
    for r in random.Random(seed).sample(short, len(short)):
        if len(out) < n and r["cluster"] not in clusters:
            out.append(r)
            clusters.add(r["cluster"])
    return out


def messages(text, style, examples=()):
    m = [{"role": "system", "content": FULL if style == "full" else SHORT}]
    for r in examples:
        m += [{"role": "user", "content": r["text"]},
              {"role": "assistant", "content": json.dumps(target(r), ensure_ascii=False)}]
    return m + [{"role": "user", "content": text}]


def ask(url, model, msgs, constrained, extra):
    body = {"model": model, "messages": msgs, "temperature": 0, "max_tokens": 600, **extra}
    if constrained:
        body["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "invoice", "strict": True, "schema": JSON_SCHEMA}}
    for attempt in range(3):
        start = time.perf_counter()
        try:
            r = requests.post(url.rstrip("/") + "/chat/completions", json=body, timeout=600)
            break
        except requests.ConnectionError:
            if attempt == 2:
                raise
            time.sleep(2)
    if r.status_code == 400 and "context length" in r.text:  # too long to process counts as invalid
        return {"raw": None, "latency_s": time.perf_counter() - start, "finish": "too_long",
                "connection_retries": attempt, "prompt_tokens": 0, "completion_tokens": 0}
    r.raise_for_status()  # any other rejection is a setup bug, not a model error: stop
    d = r.json()
    return {"raw": d["choices"][0]["message"]["content"], "latency_s": time.perf_counter() - start,
            "finish": d["choices"][0]["finish_reason"], "connection_retries": attempt,
            "prompt_tokens": d["usage"]["prompt_tokens"], "completion_tokens": d["usage"]["completion_tokens"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("out")
    p.add_argument("--url", default="http://localhost:11434/v1")
    p.add_argument("--model", required=True)
    p.add_argument("--style", choices=["full", "short"], required=True)
    p.add_argument("--examples", type=int, default=0)
    p.add_argument("--constrained", action="store_true")
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--limit", type=int)
    p.add_argument("--extra", type=json.loads, default={}, help="JSON merged into each request")
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--startup-s", type=float, default=0)
    a = p.parse_args()
    rows = read_jsonl(a.data)[: a.limit]
    examples = pick_examples(read_jsonl("data/processed/train.jsonl"), a.examples) if a.examples else []

    def one(text):
        return ask(a.url, a.model, messages(text, a.style, examples), a.constrained, a.extra)

    one("WARM UP INVOICE\nTotal $1.00")  # not timed, not saved
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with ThreadPoolExecutor(a.concurrency) as pool, open(a.out, "w") as f:
        for res in pool.map(lambda r: {"id": r["id"], **one(r["text"])}, rows):
            f.write(json.dumps(res, ensure_ascii=False) + "\n")  # saved as it goes, so a crash loses little
            f.flush()
    wall = time.perf_counter() - start
    Path(a.out + ".meta.json").write_text(json.dumps({**vars(a), "wall_s": wall, "n": len(rows)}, indent=1))
    print(f"{a.out}: {len(rows)} invoices in {wall:.0f}s")


if __name__ == "__main__":
    main()
