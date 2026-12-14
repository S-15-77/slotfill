# Labelling process

Source labels are DocILE's human annotations. No model output is used as a label.

## Conversion rules

- Numeric dates are read month first, unless that is impossible. Two-digit years 00-49 are 20xx; 50-99 are 19xx.
- Dates without a full day, month and year are null.
- Amounts lose currency symbols and thousands separators and always have two decimals.
- CR, parentheses or a minus sign mean negative.
- OCR errors O for 0 and S for $ are fixed inside amounts only.
- When a field has several labelled values, any of them is accepted. Training uses the first in reading order.
- Labels the rules can't read become null and are listed in `data/processed/review.jsonl`.

## Checking a test invoice

1. Compare every field with the PDF, not with the OCR text.
2. Correct a value only if the document shows something different. Copy text as printed.
3. Leave the field empty if the invoice doesn't show it. Never calculate a value.
4. If two printed values are both reasonable, enter both, separated by ||.
   If a name label joins a person, station or brand to a company, keep it and add the company name alone.
5. Give a reason for every change.

No model has been run on the test set when this check happens.

## Results

Filled in from `python -m slotfill.data lock` and `python -m slotfill.audit report`.
