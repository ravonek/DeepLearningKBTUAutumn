# AI use statement

This project was built with the help of an Chat-Based AI(Claude, by Anthropic) What it did and did not do:

## What the AI assistant did


- **Labeled the training and validation pool.** The 2,890 rows shown for labeling were
  labeled by the AI assistant following `docs/labeling_rules.md`, reading the review text
  only (ratings hidden). These rows carry `verification_status = ai_labeled`


- Wrote `scripts/normalize_test.py`, which only converts the format of the owner's test file
  (separator, encoding, line ends, date format, label/language spelling). It never changes a
  review text or a label decision.

## What the AI assistant did NOT do

- Claude and ChatGPT did **not** collect, write, translate or edit the test set (`data/test/`), and it
  did not decide any test label (label corrections proposed by the chat assistant are described below).
- It did **not** generate any review text for training, validation or test. Synthetic
  sentences exist only in `tests/fixtures/` for unit tests.

## Architecture guidance and training

I used chat-based AI for guidance on the architecture and underlying concepts. I personally
launched the training runs after the readiness check reported `READY`. The reported
results are recorded in `results/`.

## Other AI tools used

- **Claude (chat assistant, claude.ai)** — planning and review.  Reviewed audit results, logs and files; diagnosed the MPS out-of-memory failure; proposed the wording of labeling;

- **Gemini (Google)** — Guided how properly label data for test split

## Test set: collected and labeled by hand by the owner

- All 148 test reviews were collected and labeled by hand by the owner (Kaldybekov Adilkhan)
  from Kaspi.kz, Sulpak.kz, Technodom.kz and Halyk Market, following `docs/labeling_rules.md`.
- No model in this project was trained or tuned on the test set.

## How the AI labels are checked

- **Human check:** the owner blind-labeled a stratified sample of 150 AI-labeled train/validation rows in `scripts/label_tool.py` (AI label hidden). Agreement 96.0 % (144/150), Cohen's κ = 0.94 (`results/audits/label_agreement.json`, labels in `results/audits/label_audit_owner.csv`).
Also there were also a manual check of the whole dataset
- All 2,590 labels were checked one by one
