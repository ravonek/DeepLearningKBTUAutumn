# AI use statement

This project was built with the help of a chat-based AI (Claude, by Anthropic). What it did and did not do:

## What the AI assistant did

- **Labeled the training and validation pool.** 2,890 rows were sent for labeling by the AI
  assistant following `docs/labeling_rules.md`, reading the review text only (ratings hidden).
  Of these, 2,749 rows carry `verification_status = ai_labeled`, 103 are marked `ambiguous`,
  and 38 are marked `rejected`.
- I used Claude in chat mode to help write the review-selection logic in
  `scripts/prepare_data.py` and the CSV normalization script in `scripts/normalize_test.py`.

## What the AI assistant did NOT do

- Claude and Gemini did **not** collect, write, translate or edit the test set (`data/test/`),
  and they did not decide any test label.
- No AI tool generated any review text for training, validation or test. Synthetic
  examples appear in the unit-test fixtures and the live demo. They are excluded from
  training, validation, and test.

## Architecture guidance and training

I used chat-based AI for guidance on the architecture and underlying concepts. I personally
launched the training runs after the readiness check reported `READY`. The reported
results are recorded in `results/`.

## Other AI tools used

- **Claude (chat assistant, claude.ai)** — planning and review. Reviewed audit results, logs
  and files; diagnosed an earlier MPS out-of-memory failure during setup prior to the
  `EXP01–EXP08` reproduction series (addressed by fixed `max_length` padding on MPS in
  `scripts/run_experiment.py`, after which all 8 runs in `results/experiments.csv` completed
  on attempt 1); proposed wording for the labeling rules.
- **Gemini (Google)** — guided how to properly label data for the test split.

## Test set: collected and labeled by hand by the owner

- All 148 test reviews were collected and labeled by hand by the owner (Kaldybekov Adilkhan)
  from Kaspi.kz, Sulpak.kz, Technodom.kz and Halyk Market, following `docs/labeling_rules.md`.
- No model in this project was trained or tuned on the test set.

## How the AI output was checked

- **Code and scripts:** I reviewed and verified the AI-assisted code in
  `scripts/prepare_data.py` and `scripts/normalize_test.py`, along with the audit and
  experiment outputs, and ran the unit test suite (`pytest`) and readiness checks myself.
- **Training and validation labels:** I checked the AI-generated training and validation
  labels by independently labeling a stratified sample of 150 reviews with the AI labels
  hidden. My labels matched 144 out of 150 (96.0%; Cohen’s κ = 0.94). The audit is recorded
  in `results/audits/label_agreement.json`.