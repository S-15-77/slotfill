import json

import pytest

# schema
from slotfill.schema import FIELDS, to_amount, to_date, validate

NULLS = dict.fromkeys(FIELDS)
EMPTY = {f: [] for f in FIELDS}


@pytest.mark.parametrize("text,want", [
    ("$1,234.56", "1234.56"), ("82,640.00CR", "-82640.00"), ("(50.00)", "-50.00"), ("-$5.00", "-5.00"),
    ("41 377,08 $", "41377.08"), ("$ 61,843.29", "61843.29"), ("$843.91 USD", "843.91"), ("USD8.37", "8.37"),
    ("EUR 4127,00", "4127.00"), ("583 27", "583.27"), ("7391.6", "7391.60"), ("$68.420.00", "68420.00"),
    (".00", "0.00"), ("86,431", "86431.00"), ("4270.0O", "4270.00"), ("S2,347.80", "2347.80"),
    ("$6,120.00 (U.S.)", "6120.00"), ("NOT TAXED", None), ("$23,481/year", None), ("-", None)])
def test_to_amount(text, want):
    assert to_amount(text) == want


@pytest.mark.parametrize("text,want", [
    ("02/19/03", "2003-02-19"), ("11/23/97", "1997-11-23"), ("February 17, 2003", "2003-02-17"),
    ("JuNE 9, 2004", "2004-06-09"), ("May 3rd, 2005", "2005-05-03"), ("Sept. 14, 2017", "2017-09-14"),
    ("JUL19/04", "2004-07-19"), ("16-Jul-2004", "2004-07-16"), ("27/11/1996", "1996-11-27"),
    ("2018-10-21", "2018-10-21"), ("08/17", None), ("UPON RECEIPT", None), ("02/30/2001", None), ("July 1997", None)])
def test_to_date(text, want):
    assert to_date(text) == want


def test_validate_is_strict():
    assert validate(json.dumps(NULLS)) == NULLS
    good = {**NULLS, "issue_date": "2001-02-28", "amount_due": "-5.00"}
    assert validate(json.dumps(good)) == good
    for bad in ({"issue_date": "2001-02-30"}, {"amount_due": "5"}, {"amount_due": 5.0}, {"vendor_name": ""}, {"x": "1"}):
        assert validate(json.dumps({**NULLS, **bad})) is None
    missing = dict(NULLS)
    del missing["tax_amount"]
    assert validate(json.dumps(missing)) is None
    assert validate("```json\n" + json.dumps(NULLS) + "\n```") is None
    assert validate(None) is None


# data
from slotfill.data import OUT, duplicates, page_text, read_jsonl, split_held_out


def word(v, x0, y0, x1, y1):
    return {"value": v, "geometry": [[x0, y0], [x1, y1]]}


def test_page_text_orders_rows_and_keeps_gaps():
    words = [word("$5.00", .8, .11, .9, .13), word("Total", .1, .11, .2, .13), word("Invoice", .1, .05, .24, .07),
             word("12", .25, .05, .29, .07)]
    page = {"dimensions": [1000, 1000], "blocks": [{"lines": [{"words": words}]}]}
    assert page_text(page) == "Invoice 12\nTotal   $5.00"


def doc(i, number, text, group="common"):
    return {"id": str(i), "filename": f"f{i}", "text": text, "group": group, "cluster": i,
            "gold": {**EMPTY, "invoice_number": [number], "total_amount": ["1.00"]}}


def test_duplicates_by_number_and_by_text():
    long = " ".join(f"w{i}" for i in range(50))
    a = [doc(1, "A-1", "x y z"), doc(2, "B", long), doc(3, "C", "nothing alike here")]
    b = [doc(4, "a1", "p q r"), doc(5, "D", long + " extra")]
    assert sorted(duplicates(a, b)) == [(0, 0), (1, 1)]


def test_split_is_exact_and_keeps_duplicates_together():
    rows = [doc(i, f"n{i // 2}", f"t{i} u{i} v{i}", ["unseen", "common"][i % 4 > 1]) for i in range(40)]
    dev, test = split_held_out(rows, 20)
    assert len(test) == 20 and len(dev) == 20
    assert not list(duplicates(dev, test))


@pytest.mark.skipif(not (OUT / "train.jsonl").exists(), reason="run `python -m slotfill.data build` first")
def test_no_duplicates_cross_real_splits():
    train, dev, test = (read_jsonl(OUT / f"{n}.jsonl") for n in ("train", "dev", "test_unlocked"))
    assert len(test) == 200
    assert not list(duplicates(train, dev + test)) and not list(duplicates(dev, test))


# run
from slotfill import run


def test_ask_retries_only_connection_errors(monkeypatch):
    calls = []

    class Reply:
        status_code = 200
        def raise_for_status(self): pass
        def json(self): return {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
                                "usage": {"prompt_tokens": 1, "completion_tokens": 2}}

    def post(url, json, timeout):
        calls.append(json)
        if len(calls) == 1:
            raise run.requests.ConnectionError
        return Reply()
    monkeypatch.setattr(run.requests, "post", post)
    monkeypatch.setattr(run.time, "sleep", lambda s: None)
    r = run.ask("http://x/v1", "m", [], True, {"seed": 1})
    assert r["raw"] == "{}" and r["connection_retries"] == 1
    assert calls[1]["seed"] == 1 and calls[1]["response_format"]["json_schema"]["schema"]["required"] == list(FIELDS)


def test_ask_counts_an_over_long_invoice_as_invalid(monkeypatch):
    class Reply:
        status_code, text = 400, "This model's maximum context length is 12288 tokens"
    monkeypatch.setattr(run.requests, "post", lambda *a, **k: Reply())
    assert validate(run.ask("http://x/v1", "m", [], True, {})["raw"]) is None


def test_messages_put_examples_before_the_invoice():
    m = run.messages("NEW", "full", [doc(1, "A-1", "OLD")])
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user"]
    assert m[-1]["content"] == "NEW" and validate(m[2]["content"])["invoice_number"] == "A-1"


# score
from slotfill.score import bootstrap_diff, cost_per_1000, decide, f1, percentile, score_doc, total


def test_score_doc_counts():
    gold = {**EMPTY, "vendor_name": ["ACME, Inc.", "ACME"], "total_amount": ["5.00"]}
    right = json.dumps({**NULLS, "vendor_name": "acme inc", "total_amount": "5.00"})
    c = score_doc(right, gold)
    assert (c["tp"], c["fp"], c["fn"], c["exact"]) == (2, 0, 0, True)
    c = score_doc(json.dumps({**NULLS, "total_amount": "6.00", "due_date": "2001-01-01"}), gold)
    assert (c["tp"], c["fp"], c["fn"], c["invented"], c["exact"]) == (0, 2, 2, 1, False)
    c = score_doc("not json", gold)
    assert (c["valid"], c["tp"], c["fp"], c["fn"], c["exact"]) == (False, 0, 0, 2, False)


def test_f1_bootstrap_and_percentile():
    good, bad = {"tp": 9, "fp": 1, "fn": 1}, {"tp": 5, "fp": 5, "fn": 5}
    assert f1(total([good])) == pytest.approx(0.9)
    lo, hi = bootstrap_diff([good] * 20, [bad] * 20, n=100)
    assert lo == pytest.approx(0.4) and hi == pytest.approx(0.4)
    assert percentile(range(1, 201), 0.95) == 190


def test_cost_includes_gpus_and_startup():
    batch, always = cost_per_1000({"wall_s": 360, "n": 100, "gpus": 2, "startup_s": 480}, 0.5)
    assert batch == pytest.approx(0.5 * 2 * (1 + 30 * 480 / 3600 / 40))
    assert always == pytest.approx(0.5 * 2 * 730 / 40)


def test_ship_rule_defaults_to_prompt():
    assert decide(1, 1, -0.01, 1, 2)[0] == "SHIP THE ADAPTER"
    for args in ((0.99, 1, -0.01, 1, 2), (1, 1, -0.02, 1, 2), (1, 1, -0.01, 2, 2)):
        assert decide(*args)[0] == "SHIP THE PROMPT"


# audit
from slotfill.audit import agreement, parse_form


def test_parse_form():
    gold, errors = parse_form({"vendor_name": ["A || B"], "issue_date": ["1/2/2000"]})
    assert gold["vendor_name"] == ["A", "B"] and gold["due_date"] == [] and len(errors) == 1


def test_agreement():
    a = {"1": {"gold": EMPTY}, "2": {"gold": EMPTY}}
    assert agreement(a, {"1": {"gold": {**EMPTY, "tax_amount": ["1.00"]}}}) == pytest.approx(0.9)
