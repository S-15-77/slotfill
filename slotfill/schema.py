"""Invoice schema, strict validation, and printed-text -> schema-value rules."""
import json
import re
from datetime import date

# field -> (DocILE label, kind)
FIELDS = {
    "vendor_name": ("vendor_name", "text"),
    "customer_name": ("customer_billing_name", "text"),
    "invoice_number": ("document_id", "text"),
    "order_number": ("order_id", "text"),
    "issue_date": ("date_issue", "date"),
    "due_date": ("date_due", "date"),
    "net_amount": ("amount_total_net", "amount"),
    "tax_amount": ("amount_total_tax", "amount"),
    "total_amount": ("amount_total_gross", "amount"),
    "amount_due": ("amount_due", "amount"),
}
PATTERNS = {"date": r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$", "amount": r"^-?[0-9]+\.[0-9]{2}$"}


def _prop(kind):
    s = {"type": "string"}
    if kind in PATTERNS:
        s["pattern"] = PATTERNS[kind]
    return {"anyOf": [s, {"type": "null"}]}


JSON_SCHEMA = {
    "type": "object",
    "properties": {f: _prop(k) for f, (_, k) in FIELDS.items()},
    "required": list(FIELDS),
    "additionalProperties": False,
}


def value_ok(field, v):
    if v is None:
        return True
    if not isinstance(v, str) or not v.strip():
        return False
    kind = FIELDS[field][1]
    if kind in PATTERNS and not re.fullmatch(PATTERNS[kind], v):
        return False
    if kind == "date":
        try:
            date.fromisoformat(v)
        except ValueError:
            return False
    return True


def validate(raw):
    """Return the parsed dict if raw is valid under the schema, else None. No repair."""
    try:
        d = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(d, dict) or set(d) != set(FIELDS):
        return None
    return d if all(value_ok(f, v) for f, v in d.items()) else None


def to_amount(text):
    """'$1,234.56' -> '1234.56', '82,640.00CR' -> '-82640.00'. None if unreadable."""
    s = re.sub(r"(?<=[\d.])O|O(?=[\d.])", "0", text.strip())  # OCR reads 0 as O
    s = re.sub(r"^S(?=[\d ])", "$", s)  # and $ as S
    s = re.sub(r"\(?U\.S\.\)?", " ", s)
    neg = bool(re.search(r"CR\b|^\(.*\)$|^\W*-|-\s*$", s, re.I))
    s = re.sub(r"\b(USD|USC|US|EUR|GBP|CR)\b|(?<=\d)(USD|CR)\b|\b(USD|US)(?=[\d$])", " ", s, flags=re.I)
    if re.search(r"[A-Za-z\n]", s.strip()):
        return None
    s = re.sub(r"[^\d.,\s]", "", s).strip()
    if not re.search(r"\d", s):
        return None
    m = re.search(r"[.,\s](\d{2})$", s) or re.search(r"\.(\d)$", s)
    whole, cents = (s[: m.start()], m.group(1).ljust(2, "0")) if m else (s, "00")
    out = f"{int(re.sub(r'[^0-9]', '', whole) or 0)}.{cents}"
    return "-" + out if neg and out != "0.00" else out


MONTHS = {m: i for i, m in enumerate(
    "jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}


def to_date(text):
    """Month first unless impossible. None for partial or unreadable dates."""
    s = text.strip().lower()
    if m := re.fullmatch(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", s):
        y, mo, d = m.groups()
    elif m := re.fullmatch(r"(\d{1,2})\s*[-/. ]\s*(\d{1,2})\s*[-/. ]\s*(\d{4}|\d{2})", s):
        mo, d, y = m.groups()
        if int(mo) > 12:
            mo, d = d, mo
    elif m := re.fullmatch(r"([a-z]{3,9})\W*(\d{1,2})(?:st|nd|rd|th)?\W+(\d{4}|\d{2})", s):
        mo, d, y = m.groups()
    elif m := re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th)?\W*([a-z]{3,9})\W*(\d{4}|\d{2})", s):
        d, mo, y = m.groups()
    else:
        return None
    mo = int(mo) if mo.isdigit() else MONTHS.get(mo[:3], 0)
    y = int(y)
    if y < 100:
        y += 2000 if y < 50 else 1900
    try:
        return date(y, mo, int(d)).isoformat()
    except ValueError:
        return None


def to_value(field, text):
    kind = FIELDS[field][1]
    if kind == "amount":
        return to_amount(text)
    if kind == "date":
        return to_date(text)
    return re.sub(r"\s+", " ", text).strip() or None
