# Slotfill design

Status: approved 2026-12-13. Updated the same day with details found while prototyping the plan.

## Question

Can a LoRA-tuned 4B model extract invoice fields into a strict schema as well as a prompted model of about 30B, at a lower cost per invoice? If it can't, we ship the prompt and say so.

The business case is a freight brokerage processing 40,000 carrier invoices a month. The data is a stand-in for that: DocILE holds archived corporate invoices and broadcast-advertising invoices, and we found no mention of freight. The write-up must say this, and must say that the baseline is an open model, not a frontier one.

## Constraints

- Spend is $0: a 16 GB M4 MacBook Air for development, Kaggle's free GPUs for training and the final test.
- No DocILE text goes to a commercial model API.
- Nothing from DocILE goes into git, including example invoices inside prompts. `data/`, `code.txt` and `.env` are already ignored.
- Kaggle uploads go in a private dataset, deleted after the project. The upload waits for an explicit go-ahead, because DocILE's terms on cloud storage are unconfirmed.
- The adapter stays private until DocILE confirms it can be published.

## Data

Source: DocILE annotated train and validation splits, limited to `document_type = tax_invoice`. That is 3,512 training and 338 validation invoices.

| Set | Size | Use |
|---|---|---|
| Train | 3,415 (3,512 minus 97 duplicates) | LoRA training, examples inside prompts |
| Dev | 138 | Every prompt, checkpoint and settings choice |
| Test | 200 | Final comparison only |

Dev and test both come from the validation split, sampled with a fixed seed so each keeps the same mix of layout groups.

**Duplicates.** The published splits overlap: 47 of the 338 validation invoices share an invoice number and total with a training invoice, and 19 share an original filename. Before anything else, remove a *training* invoice if it matches any dev or test invoice on one of these:

- same invoice number and same total
- same original filename
- OCR text overlap of 0.7 or more (Jaccard similarity on three-word sequences)

Apply the same test between dev and test, and keep matching invoices in the same set.

**Layout groups.** After removing duplicates, label each dev and test invoice by how many training invoices share its layout cluster: unseen (0), rare (1–3) or common (4+). Results are reported for each group. The test set has 67 unseen, 36 rare and 97 common.

**Input text.** Rebuild the page from OCR word positions: group words into rows, order them left to right, and keep wide gaps as spacing. All models get identical text.

## Schema

Ten keys, all required, each a string or null. Extra keys are invalid.

| Field | DocILE label | Format |
|---|---|---|
| `vendor_name` | `vendor_name` | text |
| `customer_name` | `customer_billing_name` | text |
| `invoice_number` | `document_id` | text |
| `order_number` | `order_id` | text |
| `issue_date` | `date_issue` | `YYYY-MM-DD` |
| `due_date` | `date_due` | `YYYY-MM-DD` |
| `net_amount` | `amount_total_net` | `-?digits.dd` |
| `tax_amount` | `amount_total_tax` | `-?digits.dd` |
| `total_amount` | `amount_total_gross` | `-?digits.dd` |
| `amount_due` | `amount_due` | `-?digits.dd` |

An output is **valid** if the first response parses as JSON and passes this schema, including real calendar dates. There are no retries or repairs, and truncated output is invalid. An invoice too long for the model also counts as invalid.

Line items and currency are out of scope. Line items would dominate the effort, and the currency label is missing on 30% of training invoices.

## Labelling process

The raw labels are DocILE's human annotations. We add two documented steps, both recorded in `docs/labelling.md`.

**1. Convert printed text to schema values**

- Numeric dates are read month first. Two-digit years 00–49 become 20xx and 50–99 become 19xx.
- Dates without a full day, month and year, such as `08/17` or `ASAP`, become null.
- Amounts lose currency symbols and thousands separators. Both `1,234.56` and `1 234,56` styles are handled. `CR`, parentheses and a minus sign mean negative.
- Anything the rules can't read is listed for manual review, never dropped silently.
- When a field has several labelled values, scoring accepts any of them. Training uses the first in reading order.

**2. Check labels by hand**

- The project owner checks all 200 test invoices against the page images before any model runs on the test set, and without seeing model output. Estimated time: 5 hours.
- A day later, 30 of them are rechecked without looking at the first answers, to measure consistency.
- 50 random training invoices are checked to estimate the training label error rate. Other training labels are not corrected.
- Every correction is logged with its reason. The test file's hash is then recorded and the file is locked.

## Models

| Arm | Model | Prompt |
|---|---|---|
| Prompted baseline | `Qwen/Qwen3-32B-AWQ` on two T4s | Full prompt: schema, rules and up to 3 training examples |
| Untuned small model | `Qwen/Qwen3-4B` | Same full prompt |
| Adapter | `Qwen/Qwen3-4B` + LoRA | Short instruction, same as in training |

- **Fallback:** use `Qwen/Qwen3-14B-AWQ` if the 32B model runs out of memory or can't finish the dev set in 3 GPU-hours. The write-up names the model used and says a weaker baseline favours the adapter.
- **Prompt effort:** up to 10 logged prompt revisions, chosen on dev. Thinking mode is off by default, with one dev trial of it on for the baseline.
- **Decoding:** temperature 0. Each arm runs with and without schema-constrained decoding. The constrained result is the headline, because that is how production would run.

Using one model family for every arm is safe here because the labels come from people, not from a model.

## Training

QLoRA with PEFT on one T4, using 16-bit floats because T4s lack bfloat16.

- Starting settings: rank 16, alpha 32, learning rate 2e-4, dropout 0.05, up to 3 epochs, maximum length 4,096 tokens.
- The checkpoint is chosen by dev F1, not by loss.
- Each run logs rank, alpha, learning rate, seed, data hash, model revision and dev scores.
- Training invoices over the length limit are skipped and counted (57 of 3,415). Test invoices are never skipped.

**Ablation:** 1,000 training invoices against the full training set, with everything else fixed. The 1,000 are a random subset of the full set. This shows how much labelling is worth paying for. Both runs use one seed, which the write-up states as a limitation.

## Scoring

- **Schema validity:** valid outputs divided by all test invoices.
- **Field F1 (headline accuracy):** pooled over all fields that have a value. A wrong value counts as both a miss and a false value. An invalid output misses every field.
- **Invented values:** how often a model fills a field whose correct answer is null.
- **Whole invoice correct:** all 10 fields right.
- **Matching:** dates and amounts must match exactly. Text fields ignore case, punctuation and spacing.
- **Uncertainty:** 95% confidence intervals from 10,000 paired bootstrap resamples of invoices.

F1 is needed because some fields are usually empty. Due date is filled on only 17% of training invoices, so always answering null would score 83% on plain accuracy.

**Large validity check.** Two import failures a week is about 9 in 40,000 invoices, or 0.02%, if each comes from one invoice. A 200-invoice test can't detect that. The adapter therefore also runs with constrained decoding on 15,000 unlabelled DocILE documents. With zero failures, the 95% upper bound is 0.02%. This measures validity only, and some of these documents may not be invoices.

## Latency and cost

- **Latency:** p50 and p95 per invoice, one request at a time, after warm-up.
- **Throughput:** invoices per hour with 16 requests in flight.
- **Nightly batch cost per 1,000:** GPU-hours at measured throughput, plus one model start-up per night, × published GPU price. Throughput is measured on dev.
- **Always-on cost per 1,000:** 730 hours × published GPU price ÷ 40.
- Arms that need two GPUs are charged for two. The price source and date are recorded.
- **Frontier estimate:** approximate token counts × published API prices. This is labelled as a cost estimate with no accuracy claim.

## Ship rule

Ship the adapter only if all three hold on the test set, with constrained decoding:

1. Its validity is no lower than the prompted baseline's.
2. The lower end of the 95% interval for (adapter F1 − baseline F1) is above −2 points.
3. Its nightly batch cost per 1,000 invoices is lower than the baseline's.

Otherwise, ship the prompt. An inconclusive interval counts as "ship the prompt". p95 latency is reported but doesn't decide, because invoice import isn't interactive.

## Code

| File | Purpose |
|---|---|
| `slotfill/schema.py` | Schema, validation, conversion rules |
| `slotfill/data.py` | Duplicate removal, splits, page text, JSONL files |
| `slotfill/run.py` | Sends invoices to any OpenAI-compatible server; saves outputs and timings |
| `slotfill/score.py` | Metrics, intervals, cost, ship rule |
| `slotfill/train.py` | QLoRA training |
| `slotfill/audit.py` | Builds a local page for checking labels against images |
| `kaggle/run.sh` | Runs each Kaggle step from a one-line notebook cell |
| `test_slotfill.py` | Checks conversion rules, scoring and that no duplicates cross splits |

Ollama and vLLM both offer an OpenAI-compatible API, so the same `run.py` works on the Mac and on Kaggle. Raw outputs are saved, so scoring can be rerun without a GPU. A failed request is retried only for connection errors, and the retry is logged.

## Order of work

1. Build data, schema and scoring, with tests passing.
2. Run the full pipeline on dev with Ollama on the Mac.
3. Check the test labels by hand, then lock the test set.
4. **Kaggle smoke test** with a few made-up invoices, so no DocILE data is uploaded. Confirm that vLLM serves a LoRA adapter on a T4 and that the 32B model fits.
5. After the upload go-ahead, tune the prompt and train both adapters, using dev only.
6. Run every arm on the test set once, then run the large validity check.
7. Write `RESULTS.md`: headline table, results by layout group, costs, ablation, limitations and recommendation. Any repeat test run is disclosed.

## Risks

| Risk | Response |
|---|---|
| vLLM can't serve LoRA on T4 (one old user report of a failure) | Merge the adapter into the model for the test, and say that live adapter loading wasn't shown |
| DocILE refuses cloud storage | Train on the Mac with MLX; vLLM serving is dropped and the write-up says so |
| Kaggle's free allowance is lower than expected (reported as about 30 hours a week) | Spread runs across weeks; cut the 15,000-document check first |
| The confidence interval is too wide to decide | The ship rule already defaults to the prompt |
