# AI use statement

This project was built with the help of an Chat-Based AI(Claude, by Anthropic) What it did and did not do:

## What the AI assistant did


- **Labeled the training and validation pool.** The 2,890 rows shown for labeling were
  labeled by the AI assistant following `docs/labeling_rules.md`, reading the review text
  only (ratings hidden). These rows carry `verification_status = ai_labeled`


- I used Claude in chat mode to help write the review-selection logic in scripts/prepare_data.py and the CSV normalization script in scripts/normalize_test.py

## What the AI assistant did NOT do

- Claude and ChatGPT did **not** collect, write, translate or edit the test set (`data/test/`), and it
  did not decide any test label.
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

I checked the AI-generated training and validation labels by independently labeling a stratified sample of 150 reviews with the AI labels hidden. My labels matched 144 out of 150 (96.0%; Cohen’s κ = 0.94). The audit is recorded in results/audits/label_agreement.json.