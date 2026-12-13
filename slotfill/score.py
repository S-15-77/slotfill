"""Metrics, confidence intervals, cost and the ship rule."""
import argparse
import json
import math
import random
import re
from collections import Counter

from slotfill.data import read_jsonl
from slotfill.schema import FIELDS, validate

INVOICES_PER_MONTH, NIGHTS, HOURS = 40000, 30, 730


def same(field, a, b):
    if FIELDS[field][1] == "text":
        a, b = (re.sub(r"[\W_]", "", x).lower() for x in (a, b))
    return a == b


def score_doc(raw, gold):
    """Counts for one invoice. An invalid output misses every filled field."""
    d = validate(raw)
    c = Counter(valid=d is not None, empty=sum(not v for v in gold.values()))
    ok = d is not None
    for f, accepted in gold.items():
        v = d[f] if d else None
        hit = v is not None and any(same(f, v, g) for g in accepted)
        c["tp"] += hit
        c["fn"] += bool(accepted) and not hit
        c["fp"] += v is not None and not hit
        c["invented"] += v is not None and not accepted
        ok = ok and (hit or (v is None and not accepted))
    c["exact"] = ok
    return c


def f1(c):
    return 2 * c["tp"] / max(2 * c["tp"] + c["fp"] + c["fn"], 1)


def total(docs):
    out = Counter()
    for c in docs:
        out.update(c)
    return out


def bootstrap_diff(a, b, n=10000, seed=0):
    """95% interval for F1(a) - F1(b), resampling the same invoices for both."""
    rng, pairs, diffs = random.Random(seed), list(zip(a, b)), []
    flat = [(x["tp"], x["fp"] + x["fn"], y["tp"], y["fp"] + y["fn"]) for x, y in pairs]
    for _ in range(n):
        t = [sum(col) for col in zip(*rng.choices(flat, k=len(flat)))]
        diffs.append(2 * t[0] / max(2 * t[0] + t[1], 1) - 2 * t[2] / max(2 * t[2] + t[3], 1))
    diffs.sort()
    return diffs[int(0.025 * n)], diffs[int(0.975 * n) - 1]


def percentile(xs, q):
    xs = sorted(xs)
    return xs[max(math.ceil(q * len(xs)) - 1, 0)]


def cost_per_1000(meta, gpu_price):
    """(nightly batch, always on). The batch figure includes one model start-up per night."""
    run_h = meta["wall_s"] / 3600 / meta["n"] * 1000
    start_h = NIGHTS * meta["startup_s"] / 3600 / (INVOICES_PER_MONTH / 1000)
    return (gpu_price * meta["gpus"] * (run_h + start_h),
            gpu_price * meta["gpus"] * HOURS / (INVOICES_PER_MONTH / 1000))


def decide(valid_a, valid_b, ci_low, cost_a, cost_b):
    checks = {"validity no lower": valid_a >= valid_b, "F1 gap above -2 points": ci_low > -0.02,
              "batch cost lower": cost_a < cost_b}
    return ("SHIP THE ADAPTER" if all(checks.values()) else "SHIP THE PROMPT"), checks


def load(data, out):
    rows, res = read_jsonl(data), {r["id"]: r for r in read_jsonl(out)}
    if set(res) != {r["id"] for r in rows}:
        raise SystemExit(f"{out} does not cover exactly the invoices in {data}")
    return rows, [res[r["id"]] for r in rows]


def summary(rows, res):
    docs = [score_doc(x["raw"], r["gold"]) for r, x in zip(rows, res)]
    t, n = total(docs), len(docs)
    line = {"validity": t["valid"] / n, "field F1": f1(t), "invented values": t["invented"] / max(t["empty"], 1),
            "whole invoice correct": t["exact"] / n}
    for g in ("unseen", "rare", "common"):
        line[f"F1 {g} layouts"] = f1(total(d for d, r in zip(docs, rows) if r["group"] == g))
    return docs, line


def main():
    p = argparse.ArgumentParser(description="Score one or more outputs; add --ship for the final decision.")
    p.add_argument("data")
    p.add_argument("outs", nargs="+", help="name=path")
    p.add_argument("--ship", nargs=2, metavar=("ADAPTER", "BASELINE"))
    p.add_argument("--throughput", nargs="*", default=[], help="name=path of the 16-at-once run")
    p.add_argument("--gpu-price", type=float, help="USD per GPU-hour")
    a = p.parse_args()
    if a.ship and not (a.gpu_price and {x.split("=")[0] for x in a.throughput} >= set(a.ship)):
        p.error("--ship needs --gpu-price and a --throughput run for both arms")
    docs, lines = {}, {}
    for name, path in (x.split("=", 1) for x in a.outs):
        rows, res = load(a.data, path)
        docs[name], lines[name] = summary(rows, res)
        meta = json.load(open(path + ".meta.json"))
        if meta["concurrency"] == 1:
            lat = [x["latency_s"] for x in res]
            lines[name] |= {"p50 s": percentile(lat, 0.5), "p95 s": percentile(lat, 0.95)}
        lines[name]["mean tokens in"] = sum(x["prompt_tokens"] for x in res) / len(res)
        lines[name]["mean tokens out"] = sum(x["completion_tokens"] for x in res) / len(res)
    for name, path in (x.split("=", 1) for x in a.throughput):
        meta = json.load(open(path + ".meta.json"))
        lines[name]["invoices per hour"] = meta["n"] / meta["wall_s"] * 3600
        if a.gpu_price:
            lines[name]["batch $/1,000"], lines[name]["always-on $/1,000"] = cost_per_1000(meta, a.gpu_price)
    print("| metric | " + " | ".join(lines) + " |\n|---" * 1 + "|---" * len(lines) + "|")
    for k in dict.fromkeys(k for v in lines.values() for k in v):
        print(f"| {k} | " + " | ".join(f"{v[k]:.3f}" if k in v else "-" for v in lines.values()) + " |")
    if a.ship:
        x, y = a.ship
        lo, hi = bootstrap_diff(docs[x], docs[y])
        verdict, checks = decide(lines[x]["validity"], lines[y]["validity"], lo,
                                 lines[x]["batch $/1,000"], lines[y]["batch $/1,000"])
        print(f"\nF1 {x} - {y}: 95% CI [{lo * 100:+.1f}, {hi * 100:+.1f}] points")
        for k, v in checks.items():
            print(f"- {k}: {'pass' if v else 'FAIL'}")
        print(verdict)


if __name__ == "__main__":
    main()
