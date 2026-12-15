# Part D: support assistant

<!-- BEGIN index -->
## Task 2: retrieval index

Corpus: 18 policy documents from `data/help_center.json`, each indexed as the string `<doc_id>: <text>` (for example `ZPOL-RF-01: Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app.`). Embedding model: `sentence-transformers/all-MiniLM-L6-v2`, normalised embeddings, the same model for documents and queries. Asserted: vector dimension 384, and every vector has unit length (largest deviation 7.6e-08, limit 1e-6).

**Chunking.** Longest policy text: **130** characters; longest indexed string: **142** characters. A recursive character splitter with chunk size 300 leaves all 18 documents as a single chunk, in both forms, so one document is one chunk. Each policy is one self-contained rule, so splitting it would separate a condition from its time limit or amount and could only damage retrieval.

**Store.** Persisted ChromaDB collection `help_center` in `chroma_store/` (listed in `.gitignore`; rebuilt by `scripts/partD_build_index.py`), created with cosine distance; similarity = 1 - distance. Verified by checking that Chroma's distance equals 1 minus the cosine similarity computed by hand. Metadata: `category` = the two letters after `ZPOL-`. Collection count: **18**.

**Metadata-filtered query** (only refund policies, `where={"category": "RF"}`) for "How long are gift cards valid?":

| rank | doc_id | similarity | text |
|---|---|---|---|
| 1 | ZPOL-RF-01 | 0.3210 | Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app. |
| 2 | ZPOL-RF-02 | 0.2830 | An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days. |
| 3 | ZPOL-RF-03 | 0.1756 | An order cancelled after preparation has started receives a refund of at most 50 percent of the food value. |
<!-- END index -->

<!-- BEGIN triage -->
## Task 1: ticket triage with two prompts (Qwen 2.5 0.5B Instruct, greedy decoding)

Evaluation set: `tickets.sample(100, random_state=42)` (78 distinct texts). The six few-shot example texts are asserted, by text, to be absent from that sample, and every category keeps at least 11 distinct unused texts. An invalid or unparsable output counts as an error (a wrong prediction).

| prompt | accuracy | invalid outputs | invalid rate |
|---|---|---|---|
| zero-shot | 0.5400 | 0 | 0.0000 |
| few-shot | 0.9000 | 0 | 0.0000 |


**zero-shot: per-class precision and recall**

| category | precision | recall | f1 | support |
|---|---|---|---|---|
| delivery_delay | 0.3913 | 1.0000 | 0.5625 | 18 |
| refund | 0.0000 | 0.0000 | 0.0000 | 13 |
| wrong_item | 0.6000 | 0.3333 | 0.4286 | 18 |
| payment_failure | 0.5000 | 0.6087 | 0.5490 | 23 |
| food_quality | 1.0000 | 0.7333 | 0.8462 | 15 |
| account | 1.0000 | 0.3846 | 0.5556 | 13 |

**zero-shot: confusion matrix** (rows = true category, columns = predicted; 0 invalid outputs are not in the matrix, so rows can sum to less than the support)

| true \ predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
|---|---|---|---|---|---|---|
| delivery_delay | 18 | 0 | 0 | 0 | 0 | 0 |
| refund | 4 | 0 | 0 | 9 | 0 | 0 |
| wrong_item | 12 | 0 | 6 | 0 | 0 | 0 |
| payment_failure | 9 | 0 | 0 | 14 | 0 | 0 |
| food_quality | 0 | 0 | 4 | 0 | 11 | 0 |
| account | 3 | 0 | 0 | 5 | 0 | 5 |

**few-shot: per-class precision and recall**

| category | precision | recall | f1 | support |
|---|---|---|---|---|
| delivery_delay | 0.9474 | 1.0000 | 0.9730 | 18 |
| refund | 1.0000 | 1.0000 | 1.0000 | 13 |
| wrong_item | 0.8947 | 0.9444 | 0.9189 | 18 |
| payment_failure | 0.9444 | 0.7391 | 0.8293 | 23 |
| food_quality | 1.0000 | 0.8667 | 0.9286 | 15 |
| account | 0.6667 | 0.9231 | 0.7742 | 13 |

**few-shot: confusion matrix** (rows = true category, columns = predicted; 0 invalid outputs are not in the matrix, so rows can sum to less than the support)

| true \ predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
|---|---|---|---|---|---|---|
| delivery_delay | 18 | 0 | 0 | 0 | 0 | 0 |
| refund | 0 | 13 | 0 | 0 | 0 | 0 |
| wrong_item | 1 | 0 | 17 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 17 | 0 | 6 |
| food_quality | 0 | 0 | 2 | 0 | 13 | 0 |
| account | 0 | 0 | 0 | 1 | 0 | 12 |
<!-- END triage -->

<!-- ANALYSIS: written by me, kept when the script is re-run -->

What the few-shot examples changed: Accuracy rose from 0.54 to 0.90 on the same 100 tickets, and neither prompt produced an invalid output, so the six examples did not change the format, which the zero-shot prompt already followed. They changed which categories the model chose. Without examples it never predicted refund (recall 0.00; 9 refund tickets went to payment_failure and 4 to delivery_delay) and it sent 12 of 18 wrong_item tickets to delivery_delay, which is why that label's precision was only 0.39. With one worked example per category, refund reaches precision and recall of 1.00 and wrong_item recall rises from 0.33 to 0.94. The main remaining error is 6 of 23 payment_failure tickets labelled account (recall 0.74, and account precision 0.67), and 2 food_quality tickets labelled wrong_item. These are only 100 tickets, built from a small set of base complaints with different endings, so one repeated complaint can move several percentage points. I would treat 0.90 as a rough figure.
