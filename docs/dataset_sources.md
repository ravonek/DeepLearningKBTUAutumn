# Dataset sources

## Used for training and validation

| Source | Content used | Size used | License | Pinned revision |
|---|---|---|---|---|
| [Hplss/wb-review-dataset](https://huggingface.co/datasets/Hplss/wb-review-dataset) | Russian Wildberries product reviews (`text` + `pros` + `cons`), `product_id` for grouping | 27,248 rows in the pool, 1,286 in train+validation | CC BY-NC-SA 4.0 | `c207a9df3e78b0fbf22ece02dcafdd84481165b1` |
| [issai/kazsandra](https://huggingface.co/datasets/issai/kazsandra) ([paper](https://arxiv.org/abs/2403.19335)) | `market` domain only: Kaspi.kz and Flip.kz product reviews, mostly Kazakh | 27,213 Kaspi + 1,825 Flip rows in the pool (after removing empty and duplicate texts); 1,459 in train+validation | CC BY 4.0 (gated: access terms must be accepted on Hugging Face) | `a39e47875861b4f3bdf697b5fb768a1fdd95869a` |

Pool counts: `results/audits/pool_summary.json`; counts per split: `results/audits/data_summary.json`.

### Known properties and limitations (relevant for the results)

- **Wildberries keeps only reviews of 20–300 words** (filter documented on its dataset
  card). The training data therefore contains **no short Russian reviews**, while the Kazakh
  reviews are short (median 10 words vs 32 for Russian in train: `train_median_words` in `results/audits/data_summary.json`, figure `results/figures/fig02_lengths`).
  Review length is confounded with language. In the fixed test set, **41 of 60** Russian
  reviews are shorter than 20 words, compared with **0 of 1,109** Russian training reviews.
  Short Russian reviews in the test set are out of distribution for both models, and this
  length shift may have contributed to the validation-to-test drop (its contribution was not
  measured separately).
- Phone numbers and e-mails are redacted by the Wildberries dataset authors. Our PII scan
  found no phone / e-mail / order-number patterns in train or validation
  (`results/audits/audit.md`). Some reviews contain first names (e.g. thanking a courier);
  for this reason the processed text files are **not committed**: they are rebuilt from the
  pinned sources (`python scripts/prepare_data.py --download --pool --apply --split`), and the
  rebuild is checked against SHA-256 checksums in `results/audits/data_summary.json`.
- KazSAnDRA has **no author or product ids**: each review is its own group, so author
  independence between train and validation is UNVERIFIED.
- KazSAnDRA's 1–5 score and Wildberries' rating are **not used as labels**. They were used
  only to choose which rows to show for labeling (more low-rated rows, so that complaint
  classes appear), and were hidden from the labeler.
- KazSAnDRA contains very few Kazakh "wrong item" complaints; even after a targeted second
  round the train set has 36 such rows (see `shortfall_to_150_train`).
- **Leakage risk for the owner's test set:** KazSAnDRA's market domain comes mostly from
  Kaspi.kz, and so do most of the owner's test reviews. See the decision below.

### Decision: Kaspi.kz stays in training and is also a test source

**Facts** (`results/audits/data_report.md`): Kaspi.kz is 28,347 of the 30,289 reviews (93.6%) in
the raw KazSAnDRA market domain, and 1,181 of the 1,235 Kazakh training reviews. The owner's
test set is collected from Kaspi.kz, Sulpak.kz, Technodom.kz and Halyk Market. The exact
counts per platform are written to `data_report.md` and `data/test/test_manifest.json`
once the test set exists.

**Why Kaspi stays in training:** without Kaspi only 54 Kazakh training reviews (Flip.kz)
would remain, which is too few for a Kazakh classifier.

**Risks and how they are handled:**
1. *The same review in KazSAnDRA and in the test set.* Older Kaspi reviews may be in KazSAnDRA.
   `scripts/audit.py` compares every test review with all KazSAnDRA domains, not only market:
   exact, normalized, and rapidfuzz ≥ 90.
   - A match of a text with ≥ 5 words is a **FAIL**. The review must be removed before freezing,
     and training is blocked until then.
   - A shorter match is a **WARN**. Generic texts such as "Керемет!" are written independently
     by many people. These matches are still listed in `results/audits/duplicate_candidates.csv`,
     and the owner decides on each.
   - Any match with train or validation is a FAIL, whatever the length.
2. *Same products and same site style.* This cannot be detected: KazSAnDRA has no product ids.
   Kaspi test reviews are in-domain for the Kazakh training data, so they may be easier.
   `scripts/final_eval.py` therefore reports Macro-F1 separately for **Kaspi** and
   **non-Kaspi** test reviews, with n next to each score (no score if n < 20). A clearly
   higher Kaspi score is reported as a domain or overlap advantage, not as general ability.

### License notes

- Wildberries data is NonCommercial-ShareAlike: this project is non-commercial coursework,
  and any redistributed derivative (we redistribute only ids + labels in
  `data/processed/labels.csv`) is under CC BY-NC-SA 4.0.
- KazSAnDRA: CC BY 4.0. Cite: Yeshpanov & Varol, "KazSAnDRA: Kazakh Sentiment Analysis
  Dataset of Reviews and Attitudes", LREC-COLING 2024.

## Considered and rejected

| Dataset | Reason |
|---|---|
| Darmm/darmm-sentiment-kk | Template-like two-word texts; looks synthetic, not real reviews. |
| kkenbbi/kazakh_reviews_2gis | No license; reviews of places (2GIS), not products. |
| R3iwan/entertainment-reviews-kazakh | Entertainment domain, not e-commerce products. |
| TilQazyna/til-kk-sentiment-v1 | Gated with manual approval; not available in time. |
| Other KazSAnDRA domains (appstore, mapping, bookstore) | Apps, places and books, not delivered products; used only in the leakage audit. |

## Test set

I opened the product pages and manually copied and labeled all 148 test reviews (no automated
scraping was used; see `docs/ai_use_statement.md`). The reviews are in Kazakh, Russian, and
mixed language, follow the schema in `data/templates/test_template.csv`, were frozen with
`scripts/freeze_test.py` (SHA-256 in `data/test/test_manifest.json`), and were published before
training for the Autumn series.

### Owner review of short-text audit warnings (`duplicate_candidates.csv`)

`results/audits/audit.md` reports `0` matches between `data/test/test.csv` and `train` or
`validation`, and three short-text `WARN` matches (< 5 words) against the unlabeled pool or
raw KazSAnDRA (`results/audits/duplicate_candidates.csv`). All three were reviewed and kept
as independent real reviews:

- `CAND_113` (`"Жақсы, керемет."`, 2 words, Sulpak.kz, 2026-11-17): generic two-word praise;
  matches unlabeled pool / KazSAnDRA entries (28 short texts across KazSAnDRA), not in train or validation.
- `CAND_144` (`"Өте жақсы!"`, 2 words, Halyk Market, 2026-12-17): generic two-word praise;
  matches unlabeled pool / KazSAnDRA entries (55 short texts across KazSAnDRA), not in train or validation.
- `CAND_018` (`"Зор екені маған ұнады."`, 4 words, Kaspi.kz, 2026-12-16): generic short praise;
  near-match (ratio 91) only with a single KazSAnDRA `appstore` review (`ksd_pla018427pla`,
  outside the `market` domain and outside the labeling pool).

All three reviews were posted in November–December 2026 (after KazSAnDRA's 2024 release),
and `CAND_113` and `CAND_144` come from non-KazSAnDRA platforms (Sulpak.kz and Halyk Market).
