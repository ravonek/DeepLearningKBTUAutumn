# Selected test errors (per model family, by language)

Columns: true label, BiLSTM prediction (confidence), Transformer prediction (confidence), words, BiLSTM <UNK> share. `cause` gives one primary cause category followed by the explanation (filled in by a human).

Cause categories: `damage_on_receipt`, `quality_vs_wrong_item`, `too_short`, `praise_masks_complaint`, `label_doubt`, `several_issues`, `negation`, `praise_plus_minor` (`praise_masks_complaint` and `negation` are separated from `praise_plus_minor` so praise overshadowing a serious complaint and negated defect wording are not conflated with accepted minor issues; `code_switching` and `typos_translit` appear as secondary factors in the explanations).

## Summary by primary cause (20 unique reviews)

Each review appearing under both models (`CAND_004`, `CAND_011`, `CAND_078`, `CAND_134`) carries the same primary cause in both tables.

| Primary cause | kz | ru | mix | Total |
|---|---|---|---|---:|
| `damage_on_receipt` | 2 · CAND_002, CAND_020 | 1 · CAND_102 | 2 · CAND_004, CAND_011 | 5 |
| `quality_vs_wrong_item` | 2 · CAND_055, CAND_078 | 0 | 2 · CAND_021, CAND_056 | 4 |
| `too_short` | 1 · CAND_009 | 0 | 1 · CAND_008 | 2 |
| `praise_masks_complaint` | 1 · CAND_049 | 2 · CAND_127, CAND_134 | 0 | 3 |
| `label_doubt` | 1 · CAND_051 | 1 · CAND_120 | 0 | 2 |
| `several_issues` | 0 | 1 · CAND_027 | 1 · CAND_023 | 2 |
| `negation` | 0 | 1 · CAND_109 | 0 | 1 |
| `praise_plus_minor` | 0 | 1 · CAND_096 | 0 | 1 |
| **Total** | **7** | **7** | **6** | **20** |

# BiLSTM: 66 wrong test reviews

## BiLSTM, kz (22 wrong, 4 shown)

| id | true | BiLSTM | Transformer | words | UNK | text | cause |
|---|---|---|---|---|---|---|---|
| CAND_055 | wrong_item | quality_problem (1.00) | quality_problem (0.88) | 17 | 0.235 | Нашар алмаңыздар. Размерлері келмейді, шұпаралары түгел емес. Әлі 1 полкасы жоқ. Каспиде үлкен болғанымен, былай кішкентай екен. | `quality_vs_wrong_item`: Missing parts and size mismatch paired with strong general criticism ("Нашар") were classified as a product defect. |
| CAND_020 | delivery_problem | quality_problem (0.99) | quality_problem (0.60) | 6 | 0.5 | Асты мыжылып келді, резиналары кірмеи қалды. | `damage_on_receipt`: Damage on receipt ("мыжылып келді") was classified as a product defect; short text and 50% BiLSTM <UNK> may also contribute. |
| CAND_051 | wrong_item | quality_problem (0.99) | quality_problem (0.94) | 4 | 0.0 | Үлкен размер болып қалды. | `label_doubt`: Ambiguous size complaint: the text does not say whether the wrong size was sent or the item simply runs large. |
| CAND_078 | wrong_item | quality_problem (0.99) | quality_problem (0.97) | 4 | 0.5 | Ішінен екі таяқшасы шықпады. | `quality_vs_wrong_item`: Missing parts ("екі таяқшасы шықпады") were classified as a product defect; very short context and 50% BiLSTM <UNK> may also limit disambiguation. |

## BiLSTM, mix (12 wrong, 4 shown)

| id | true | BiLSTM | Transformer | words | UNK | text | cause |
|---|---|---|---|---|---|---|---|
| CAND_004 | delivery_problem | quality_problem (1.00) | quality_problem (0.96) | 15 | 0.4 | Алған мицелярка тесілген болып шығыпты только что постоматтан алдым пакетінің өзінде су болып солай тұрды. | `damage_on_receipt`: Delivery cue overlooked: the package was already wet at pickup (code-switching and 40% BiLSTM <UNK> may be a secondary factor). |
| CAND_011 | delivery_problem | positive (0.91) | quality_problem (0.98) | 17 | 0.353 | Товар қатты мұз қатып қалған, жарайды, күн суық, түсінемін. Ерісе бұзылмай ма екен, сыртына ағып жатыр уже. | `damage_on_receipt`: Transit freezing and leaking were classified as quality_problem by DistilBERT; forgiving phrasing ("жарайды, түсінемін") and mixed-language <UNK> may have pushed BiLSTM to positive. |
| CAND_056 | wrong_item | quality_problem (0.90) | quality_problem (0.95) | 11 | 0.455 | Өте нашар. Выдвижной ящиқтың направляющийі жоқ, мойкасы жоқ. Продавец связьқа шықпайды. | `quality_vs_wrong_item`: Missing parts were classified as a product defect (strong negative opener "Өте нашар", code-switching, and ~46% BiLSTM <UNK> may add to the confusion). |
| CAND_023 | wrong_item | positive (0.87) | quality_problem (0.59) | 28 | 0.214 | Тапсырыс бергенде суретте 60 кг деп тұр, соған тапсырыс бердім, бірақ сыртында 48 кг деген жазуы бар келді. Сосын трубаларының кішігірім даттары бар, былай енді норм, заттары түгел | `several_issues`: Multiple issues in mixed text: wrong capacity (48 kg vs 60 kg) is paired with minor rust (likely pulling DistilBERT to quality_problem) and a softened ending ("былай енді норм", likely pulling BiLSTM to positive). |

## BiLSTM, ru (32 wrong, 4 shown)

| id | true | BiLSTM | Transformer | words | UNK | text | cause |
|---|---|---|---|---|---|---|---|
| CAND_027 | delivery_problem | quality_problem (0.98) | wrong_item (0.56) | 31 | 0.176 | Доставили не вовремя, телефоны отключены, пришлось ждать два дня, потребовали 10 000 тг за сбор, хотя ранее об этом нигде не указывали, что будет платно, пришлось платить. Одни мин | `several_issues`: Explicit late-delivery cue ("Доставили не вовремя") was overlooked amid the complaint about waiting and an undisclosed assembly fee. |
| CAND_134 | quality_problem | positive (0.98) | positive (0.97) | 13 | 0.462 | Достоинства: Все нравиться, работает тиха Недостатки: Первую неделю пахла горелый Комментарий: Стирает хорошо | `praise_masks_complaint`: Praise overshadowed a serious complaint about a burning smell. |
| CAND_102 | delivery_problem | quality_problem (0.95) | quality_problem (0.57) | 20 | 0.45 | Сегодня привезли машинку. Я в ужасе. Панель лопнула. Поддон из пенопласта полный воды. Не ожидала такого от Сулпака. Приезжайте, заберите. | `damage_on_receipt`: Damage on receipt: the cracked panel and water-filled packaging right after delivery ("Сегодня привезли") were classified as a product defect. |
| CAND_109 | positive | quality_problem (0.95) | wrong_item (0.49) | 9 | 0.444 | Стиральная машина отличная, тихая, не шатает. По инструкции подключили. | `negation`: Purely positive review: negated defect wording ("не шатает") may have misled both models away from positive, with 44% <UNK> as a possible extra factor for BiLSTM. |

# Transformer: 61 wrong test reviews

## Transformer, kz (27 wrong, 4 shown)

| id | true | BiLSTM | Transformer | words | UNK | text | cause |
|---|---|---|---|---|---|---|---|
| CAND_049 | wrong_item | positive (0.84) | positive (0.98) | 8 | 0.125 | Жақсы сияқты, мен таңдағаннан басқа түсін салып жіберіпті. | `praise_masks_complaint`: Praise ("Жақсы сияқты") overshadowed the complaint that the wrong color was sent. |
| CAND_002 | delivery_problem | quality_problem (0.68) | quality_problem (0.97) | 5 | 0.4 | қақпағы сынған ішіндегісі ағып кеткен. | `damage_on_receipt`: Damage on receipt: the broken cap and leak were classified as a product defect. |
| CAND_078 | wrong_item | quality_problem (0.99) | quality_problem (0.97) | 4 | 0.5 | Ішінен екі таяқшасы шықпады. | `quality_vs_wrong_item`: Missing parts ("екі таяқшасы шықпады") were classified as a product defect; very short context and 50% BiLSTM <UNK> may also limit disambiguation. |
| CAND_009 | delivery_problem | quality_problem (0.67) | quality_problem (0.97) | 3 | 0.333 | Ағып кеткен сыртына. | `too_short`: Very short text (3 words) mentions only a leak without an explicit delivery cue, so models likely defaulted to a product defect. |

## Transformer, mix (11 wrong, 4 shown)

| id | true | BiLSTM | Transformer | words | UNK | text | cause |
|---|---|---|---|---|---|---|---|
| CAND_011 | delivery_problem | positive (0.91) | quality_problem (0.98) | 17 | 0.353 | Товар қатты мұз қатып қалған, жарайды, күн суық, түсінемін. Ерісе бұзылмай ма екен, сыртына ағып жатыр уже. | `damage_on_receipt`: Transit freezing and leaking were classified as quality_problem by DistilBERT; forgiving phrasing ("жарайды, түсінемін") and mixed-language <UNK> may have pushed BiLSTM to positive. |
| CAND_021 | wrong_item | quality_problem (0.86) | quality_problem (0.97) | 13 | 0.231 | В принципе, бағасына тұрарлық. Но бір шуруп жетпеді. Қатты ауыр зат көтере қоймас. | `quality_vs_wrong_item`: Missing part ("бір шуруп жетпеді") paired with a durability remark ("ауыр зат көтере қоймас") and code-switching was likely classified as a product defect. |
| CAND_008 | delivery_problem | quality_problem (0.48) | quality_problem (0.97) | 6 | 0.333 | Қрышкасы бос па, ағып кетіпті біраз. | `too_short`: Short mixed-language leak complaint ("Қрышкасы бос па, ағып кетіпті") lacks an explicit delivery cue, so models likely classified it as a product defect. |
| CAND_004 | delivery_problem | quality_problem (1.00) | quality_problem (0.96) | 15 | 0.4 | Алған мицелярка тесілген болып шығыпты только что постоматтан алдым пакетінің өзінде су болып солай тұрды. | `damage_on_receipt`: Delivery cue overlooked: the package was already wet at pickup (code-switching and 40% BiLSTM <UNK> may be a secondary factor). |

## Transformer, ru (23 wrong, 4 shown)

| id | true | BiLSTM | Transformer | words | UNK | text | cause |
|---|---|---|---|---|---|---|---|
| CAND_134 | quality_problem | positive (0.98) | positive (0.97) | 13 | 0.462 | Достоинства: Все нравиться, работает тиха Недостатки: Первую неделю пахла горелый Комментарий: Стирает хорошо | `praise_masks_complaint`: Praise overshadowed a serious complaint about a burning smell. |
| CAND_120 | positive | quality_problem (0.79) | quality_problem (0.95) | 32 | 0.333 | Достоинства: Высокая мощность Недостатки: Трубка не собирается Комментарий: Высокая мощность всасывания, имеются 2 насадки. Однако трубка не собирается, из-за этого немного неудобн | `label_doubt`: Borderline label / mixed review: the repeated defect mention ("трубка не собирается") outweighed the praise and led both models to quality_problem. |
| CAND_127 | quality_problem | positive (0.94) | positive (0.92) | 10 | 0.3 | Достоинства: внешний экран Недостатки: батарейка слабоватая Комментарий: очень хороший смартфон | `praise_masks_complaint`: Praise ("очень хороший смартфон") overshadowed a mildly worded battery complaint ("батарейка слабоватая"). |
| CAND_096 | positive | delivery_problem (0.61) | quality_problem (0.91) | 24 | 0.083 | Все хорошо работает, но единственное в упаковке в одном месте написано производство Индия, а в другом месте Китай. В описание товара производитель не указано. | `praise_plus_minor`: Praise plus a minor packaging/description discrepancy ("в упаковке" and conflicting country of origin) likely misled the models into delivery_problem and quality_problem. |
