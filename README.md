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

## Labeling rules

Each review receives one label from `configs/labels.yaml`, or an out-of-training
status (`ambiguous` or `rejected`). See the [full labeling rules](docs/labeling_rules.md)
for all edge cases and additional examples.

| Label | Definition |
|---|---|
| `positive` | The reviewer is satisfied or says the item is OK, with no substantive unresolved complaint. |
| `quality_problem` | The correct item has a defect, performs poorly, or differs from its description. |
| `delivery_problem` | The complaint concerns delivery, pickup, or physical damage found on receipt. |
| `wrong_item` | The buyer received a different item or variant, the wrong quantity, or an incomplete set. |

### Decision order

1. Mark out-of-scope text as `rejected` under rule C.
2. If there is no substantive unresolved complaint, assign `positive`.
3. If there are several complaints, use the one the reviewer emphasizes most. If distinct complaints are equally important, use `wrong_item` > `quality_problem` > `delivery_problem`.
4. If the text leaves the nature of the complaint unclear, mark it `ambiguous`.

- **A.** Physical damage found on receipt goes to `delivery_problem` unless the reviewer attributes it to the product. Defects that appear during use go to `quality_problem`.
- **B.** Praise with a minor issue the buyer accepts goes to `positive`. A substantive complaint takes precedence over praise.
- **C.** Price-only, policy-only, availability-only, or no-opinion reviews are `rejected`.
- **Language.** Use `mix` if the review has a phrase of at least two words in the other language or roughly 20% of its words are in that language. Isolated loanwords and brand names do not count.

### Labeled examples

| ID | Label | Text | Rule applied |
|---|---|---|---|
| `ksd_kas008869kas` | `positive` | Жақсы, сапалы екені көрініп тұр. Уакытынан 2 күн кешігіп келді. | Praise + 2-day delay without complaint (rule B) |
| `ksd_kas025097kas` | `quality_problem` | Өте жеңіл, суреттегіге сай келмейді. Өте нашар. | Same item, differs from photo |
| `wb_10124` | `delivery_problem` | Этот товар доставлен не был, я его не получила. Кто отметил, что товар доставлен?… | Not delivered |
| `ksd_kas026915kas` | `wrong_item` | Бәрі жақсы, ұнады! Мен тапсырыс берген түс емес, басқа түсін беріп жіберген. | Different color than ordered |
| `wb_23469` | `ambiguous` | Я сильно расстроена на самом деле, я больше всего ждала это белье… я вот теперь не знаю что делать… | Dissatisfied, no reason given |
| `wb_3449` | `rejected` | Здравствуйте, вы когда собираетесь проверить заявку на возврат, почему так долго… | Only about the return process (rule C) |
| `wb_8794` | `delivery_problem` | Получила духи, разбитый флакон пустой… | Arrived broken, no cause given (rule A) |

## Project materials

- [Report](deliverables/report/report.pdf)
- [Defense slides](deliverables/slides/slides.pdf)
- [Data sources](docs/dataset_sources.md) and [labeling rules](docs/labeling_rules.md)
- [Frozen test and SHA-256 manifest](data/test/)
- [AI-use statement](docs/ai_use_statement.md)
