# BiLSTM vs fine-tuned DistilBERT for Kazakh and Russian reviews

CSCI1409 · Option C · KBTU

The models classify Kazakh, Russian, and mixed-language product reviews into
four classes. They predict positive, quality_problem, delivery_problem, or
wrong_item.

## Results

Test results use the fixed set of 148 reviews. Values are the mean ± sample
standard deviation over seeds 42, 123, and 777 at a 128-token limit.

| Model | Test Macro-F1 | Test accuracy |
|---|---:|---:|
| BiLSTM | 0.4709 ± 0.0257 | 0.5653 ± 0.0319 |
| DistilBERT | 0.4815 ± 0.0241 | 0.5833 ± 0.0078 |

- [Experiment log](results/experiments.csv)
- [Validation decisions](results/validation_summary.md)
- [Test results and per-language scores](results/summary.md)
- [Saved predictions](results/predictions)
- [Error analysis](results/errors/selected.md)

## Run the demo

Use Python 3.13. The notebook takes the BiLSTM from EXP01 and DistilBERT from
EXP04. Both checkpoints and their preprocessing files are available in the
[Autumn weights repository](https://huggingface.co/ravonek/deeplearningkbtuautumn-weights).

Run from the project root.

```bash
make setup
.venv/bin/hf download ravonek/deeplearningkbtuautumn-weights \
  --include 'EXP01/**' --include 'EXP04/**' --local-dir results/runs
.venv/bin/python scripts/predict.py --run results/runs/EXP04 \
  --text "Заказал синюю кружку, а пришла белая."
```

For the two-model demo, open [demo.ipynb](notebooks/demo.ipynb) and choose
the project’s .venv kernel. The setup cell loads the checkpoints. The inference
cell accepts a new review.

To verify test metrics from the saved predictions, run
`.venv/bin/python scripts/recompute_metrics.py`.

## Reproduce the data splits

Use Python 3.13 and accept the KazSAnDRA access terms on Hugging Face.
Run these commands from the project root.

```bash
make setup
.venv/bin/hf auth login
make test && make data && make audit && make ready
```

The expected splits are 2,353 training reviews and 392 validation reviews.
The fixed test set contains 148 reviews. See the [data audit](results/audits/audit.md)
and [dataset summary](results/audits/data_report.md).

Training commands, seeds, and run status are recorded in the
[experiment log](results/experiments.csv). To verify the published test metrics,
run `.venv/bin/python scripts/recompute_metrics.py`.

## Project materials

- [Report](deliverables/report/report.pdf)
- [Defense slides](deliverables/slides/slides.pdf)
- [Data sources](docs/dataset_sources.md) and [labeling rules](docs/labeling_rules.md)
- [Frozen test and SHA-256 manifest](data/test/)
- [AI-use statement](docs/ai_use_statement.md)
