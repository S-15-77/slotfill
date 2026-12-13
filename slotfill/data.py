"""Build train/dev/test files from DocILE. Usage: python -m slotfill.data build|lock|unlabeled"""
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from slotfill.schema import FIELDS, to_value

ROOT, OUT = Path("data/docile"), Path("data/processed")
SEED, N_TEST, N_SMALL, N_UNLABELED = 13, 200, 1000, 15000


def read_json(p):
    return json.loads(Path(p).read_text())


def write_jsonl(p, rows):
    Path(p).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def read_jsonl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines()]


def page_text(page):
    """Rebuild visual rows from word boxes; wide horizontal gaps become three spaces."""
    h, w = page["dimensions"]
    words = []
    for b in page["blocks"]:
        for line in b["lines"]:
            for x in line["words"]:
                (x0, y0), (x1, y1) = x["geometry"]
                words.append(((y0 + y1) / 2 * h, (y1 - y0) * h, x0 * w, x1 * w, x["value"]))
    rows = []
    for word in sorted(words):
        if rows and word[0] - rows[-1][-1][0] < 0.4 * word[1]:
            rows[-1].append(word)
        else:
            rows.append([word])
    lines = []
    for row in rows:
        row.sort(key=lambda t: t[2])
        s = row[0][4]
        for a, b in zip(row, row[1:]):
            char = max((a[3] - a[2]) / max(len(a[4]), 1), 1)
            s += ("   " if b[2] - a[3] > 2 * char else " ") + b[4]
        lines.append(s)
    return "\n".join(lines)


def doc_text(doc_id):
    pages = read_json(ROOT / f"ocr/{doc_id}.json")["pages"]
    return "\n\n".join(page_text(p) for p in pages)


def load_split(name, review):
    """Tax invoices only. Labels that do not convert are appended to review."""
    rows = []
    for i in read_json(ROOT / f"{name}.json"):
        a = read_json(ROOT / f"annotations/{i}.json")
        if a["metadata"]["document_type"] != "tax_invoice":
            continue
        found = defaultdict(list)
        # reading order: page, then top, then left
        for x in sorted(a["field_extractions"], key=lambda x: (x["page"], x["bbox"][1], x["bbox"][0])):
            found[x["fieldtype"]].append(x["text"])
        gold = {}
        for f, (label, _) in FIELDS.items():
            gold[f] = []
            for t in found[label]:
                v = to_value(f, t)
                if v is None:
                    review.append({"id": i, "field": f, "text": t})
                elif v not in gold[f]:
                    gold[f].append(v)
        rows.append({"id": i, "cluster": a["metadata"]["cluster_id"],
                     "filename": a["metadata"]["original_filename"],
                     "text": doc_text(i), "gold": gold})
    return rows


def shingles(text):
    w = re.findall(r"\w+", text.lower())
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}


def keys(r):
    """Exact-match keys; two invoices sharing any key are duplicates."""
    k = {("file", r["filename"])}
    for n in r["gold"]["invoice_number"]:
        for t in r["gold"]["total_amount"]:
            k.add(("inv", re.sub(r"\W", "", n).lower(), t))
    return k


def duplicates(rows, others, threshold=0.7):
    """Yield (i, j) index pairs where rows[i] duplicates others[j]."""
    by_key, by_sh = defaultdict(set), defaultdict(list)
    osh = [shingles(o["text"]) for o in others]
    for j, o in enumerate(others):
        for k in keys(o):
            by_key[k].add(j)
        for s in osh[j]:
            by_sh[s].append(j)
    for i, r in enumerate(rows):
        hits = set().union(*(by_key.get(k, set()) for k in keys(r)))
        sh = shingles(r["text"])
        for j, n in Counter(j for s in sh for j in by_sh.get(s, ())).items():
            if n / (len(sh) + len(osh[j]) - n) >= threshold:
                hits.add(j)
        for j in hits:
            yield i, j


def components(rows):
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for i, j in duplicates(rows, rows):
        parent[find(i)] = find(j)
    out = defaultdict(list)
    for i in range(len(rows)):
        out[find(i)].append(rows[i])
    return list(out.values())


def split_held_out(rows, n_test, seed=SEED):
    """Keep duplicate groups together and layout groups proportional; largest groups placed first."""
    total = Counter(r["group"] for r in rows)
    quota = {g: int(n * n_test / len(rows)) for g, n in total.items()}
    # hand out rounding leftovers to the largest remainders
    for g in sorted(total, key=lambda g: quota[g] - total[g] * n_test / len(rows)):
        if sum(quota.values()) < n_test:
            quota[g] += 1
    comps = components(rows)
    random.Random(seed).shuffle(comps)
    comps.sort(key=len, reverse=True)
    test, dev, used = [], [], Counter()
    for c in comps:
        need = Counter(r["group"] for r in c)
        if all(used[g] + n <= quota[g] for g, n in need.items()):
            test += c
            used += need
        else:
            dev += c
    return dev, test


def target(r):
    return {f: (v[0] if v else None) for f, v in r["gold"].items()}


def build():
    if (OUT / "test.lock.json").exists():
        sys.exit("test set is locked; refusing to rebuild")
    OUT.mkdir(parents=True, exist_ok=True)
    review = []
    train, held = load_split("train", review), load_split("val", review)
    drop = {i for i, _ in duplicates(train, held)}
    kept = [r for i, r in enumerate(train) if i not in drop]
    seen = Counter(r["cluster"] for r in kept)
    for r in held:
        n = seen[r["cluster"]]
        r["group"] = "unseen" if n == 0 else "rare" if n <= 3 else "common"
    dev, test = split_held_out(held, N_TEST)
    random.Random(SEED).shuffle(kept)
    write_jsonl(OUT / "train.jsonl", kept)
    write_jsonl(OUT / "train_small.jsonl", kept[:N_SMALL])
    write_jsonl(OUT / "dev.jsonl", dev)
    write_jsonl(OUT / "test_unlocked.jsonl", test)
    write_jsonl(OUT / "review.jsonl", review)
    print(f"train {len(kept)} (removed {len(drop)} duplicates), dev {len(dev)}, test {len(test)}, "
          f"labels to review {len(review)}")
    for name, rows in (("dev", dev), ("test", test)):
        print(name, dict(Counter(r["group"] for r in rows)))


def lock():
    """Apply the owner's checks to the test set, then freeze it."""
    if (OUT / "test.lock.json").exists():
        sys.exit("already locked")
    rows, checked = read_jsonl(OUT / "test_unlocked.jsonl"), read_json("data/audit/test.json")
    missing = [r["id"] for r in rows if r["id"] not in checked]
    if missing:
        sys.exit(f"{len(missing)} test invoices not checked yet")
    changed = 0
    for r in rows:
        changed += sum(r["gold"][f] != checked[r["id"]]["gold"][f] for f in FIELDS)
        r["gold"] = checked[r["id"]]["gold"]
    write_jsonl(OUT / "test.jsonl", rows)
    digest = hashlib.sha256((OUT / "test.jsonl").read_bytes()).hexdigest()
    (OUT / "test.lock.json").write_text(json.dumps({"sha256": digest, "fields_changed": changed}))
    print(f"locked {len(rows)} invoices, {changed} of {len(rows) * len(FIELDS)} fields corrected, {digest}")


def unlabeled():
    """Text-only file for the large validity check, from downloaded unlabelled OCR chunks."""
    labelled = {p.stem for p in (ROOT / "annotations").glob("*.json")}
    ids = sorted(p.stem for p in (ROOT / "ocr").glob("*.json") if p.stem not in labelled)
    ids = random.Random(SEED).sample(ids, N_UNLABELED)
    write_jsonl(OUT / "unlabeled.jsonl", ({"id": i, "text": doc_text(i)} for i in ids))
    print(f"unlabeled {len(ids)}")


if __name__ == "__main__":
    {"build": build, "lock": lock, "unlabeled": unlabeled}[sys.argv[1]]()
