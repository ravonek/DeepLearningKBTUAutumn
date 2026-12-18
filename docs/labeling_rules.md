# Labeling rules

Written **before** any labeling. Applies to the training/validation pool (labeled by the AI
assistant, `verification_status=ai_labeled`) and to the owner's test set (labeled by hand by the owner).
**The owner finalizes these rules before labeling the test set.** Points the owner must
confirm are marked **[OWNER DECISION]**.

**Owner decisions of 2026-12-18 (rules A–C).** These replace the earlier rules for damage on
receipt, minor remarks and out-of-scope reviews. Every training/validation row these rules
could affect was re-checked and re-labeled with the same rules before any training (round 3):

- 737 candidate rows were re-read, and 90 labels changed.
- The changes are logged with ids, old and new label, rule and reason in
  `data/processed/relabel_round3.csv`.
- **A. Physical damage noticed on receipt** (broken, leaked, dented, scratched, crushed) with
  no stated cause → `delivery_problem`. If the reviewer blames product quality (e.g. calls it a
  factory defect, "брак", or says it was not transport) → `quality_problem`. Damage that appears
  during use is a product problem → `quality_problem`.
- **B. Praise + a minor remark the reviewer accepts** (minor delay, small flaw) → `positive`.
  A substantive complaint → its class.
- **C. Price only, warranty / seller policy only, item unavailable, or no opinion** → `rejected`.

Label map: `configs/labels.yaml` (order = `label_id`).

| id | label | definition |
|---|---|---|
| 0 | `positive` | The reviewer is satisfied and has **no substantive unresolved complaint**. Neutral "it's OK" reviews without a complaint also go here. |
| 1 | `quality_problem` | Complaint about **the product itself**: defect, malfunction, poor material, low durability, bad performance or characteristics (smell, taste, weak battery, too thin), or the right item does not match its description (looks different from the photo, runs small). |
| 2 | `delivery_problem` | Complaint about **getting the product**: late or not delivered, courier/pick-up point problems, package opened, product damaged in transport or because of packaging, **physical damage noticed on receipt with no stated cause** (rule A). |
| 3 | `wrong_item` | The reviewer **did not receive what was ordered**: a different product, model, color or size label than ordered, missing parts/pieces, wrong quantity. |

Language (`ru`, `kz`, `mix`) is metadata, not a label.

Two extra statuses for rows that are not used for training:
- `ambiguous`: the class cannot be decided from the text alone.
- `rejected`: out of scope (rule C). This covers:
  - not a product review;
  - only about price;
  - only about warranty or seller/shop/app policy;
  - only that the item was unavailable;
  - no opinion at all (e.g. "not used yet, will write later");
  - no usable content (e.g. emoji only).

## Decision procedure

1. Is the text a review of a purchased product with an opinion about it? If not (only price,
   warranty or seller policy, item unavailable, no opinion, no content), `rejected` (rule C).
2. Is there a **substantive** complaint that is still unresolved? A complaint is substantive
   if it affects use or value, or if the reviewer is clearly dissatisfied or wants a return or
   replacement. If there is none, `positive`.
3. Otherwise classify the complaint: was the wrong thing received? Then `wrong_item`. A
   problem in getting it? Then `delivery_problem`. A problem with the product itself? Then
   `quality_problem`.
4. If two classes are still equally plausible, `ambiguous`.

## Specific rules

| situation | rule |
|---|---|
| Several complaints | The **primary** complaint wins: the one the reviewer stresses most (most text, stated as the reason for the rating, or stated first). If they are truly equal: `wrong_item` > `quality_problem` > `delivery_problem` (the wrong or defective product matters more than how it arrived). |
| Praise + substantive complaint | The complaint wins ("looks nice but broke after a week" is `quality_problem`). |
| Praise + minor remark (rule B) | `positive` if the reviewer accepts it: "box a bit crumpled, item fine", "a small dent on one corner", "1–3 days late", or a delay mentioned without complaint. The remark is **not minor** if: it stops or limits use (broken or torn part, leak, does not work, weak core function); the reviewer evaluates it negatively ("доставка ужасная", "жеткізу нашар", "курьер ұнамады"); it reduces the rating or leads to a return; or the delay is 4 days or more, missed an event, or the wait is stressed. Receiving a different variant or missing parts is never minor (`wrong_item`). |
| Complaint already resolved | `positive` if the reviewer says it was fixed and is satisfied (e.g. the seller replaced it). |
| Damage in transport | `delivery_problem` if the reviewer blames transport or packaging, or describes a crushed or torn box together with the damage. |
| Arrived broken, no cause given (rule A) | Physically broken, leaked, dented, scratched or crushed when received: `delivery_problem`. If the reviewer blames product quality (calls it a defect or "брак", says it was not transport, or the factory seal was intact): `quality_problem`. If it does not work but has no physical damage (electronic defect): `quality_problem`. |
| Defective but the correct item | `quality_problem`. |
| Different variant | Another color, size label or model than ordered: `wrong_item`. |
| Same variant, different from photo/description | `quality_problem` (shade differs from the photo, runs small, smaller than it looked). **[OWNER DECISION]** This is the hardest boundary. |
| Missing parts in the set | `wrong_item`. If the package was opened in transit and items are missing: `delivery_problem`. |
| Fast delivery praised | It is still praise: `positive` if there is no complaint ("тез жеткізді" / "быстро доставили"). |
| Sarcasm | Label by the intended meaning. |
| Emoji only / no words | `rejected`. |
| Very short but clear | "Отлично", "Керемет": `positive`. "Не понравилось" with no reason: `ambiguous`. |
| Generic negative about the product | "Плохой товар", "сапасы нашар", "не берите": `quality_problem` (it is a judgment of the product itself). |
| Only price ("дорого", "қымбат") (rule C) | `rejected` (no class). |
| Only seller/shop/app service, warranty or return policy (rule C) | `rejected`, unless it is about delivery (then `delivery_problem`). |
| Only "the item was unavailable" (rule C) | `rejected`. If the reviewer received an alternative and gives an opinion about it, label that opinion. |
| No opinion yet ("әлі қолданбадым, кейін жазамын", "not assembled yet") (rule C) | `rejected`. "Not used yet, but overall happy" is an opinion: `positive`. |
| Spelling errors, translit, no punctuation | Label by meaning; never correct the text. |
| Code-switching (language) | `mix` = at least one phrase of two or more words in the other language, or about 20% or more of the words. Single loanwords common in everyday speech ("размер", "заказ", "доставка") and brand names do **not** make a review `mix`. |
| Late delivery (rule B) | With praise of the product and a minor delay (1–3 days or unspecified) mentioned without complaint ("Жақсы, сапалы. 2 күн кешігіп келді"): `positive`. `delivery_problem` if the delay is the complaint: 4+ days, the delivery is evaluated negatively, an event was missed, or there is no praise of the product. |
| Not the same as before / counterfeit / formula changed | `quality_problem` (the same listed product, but its content or quality differs). |
| Used or previously returned item | `quality_problem` (the right product in bad condition), unless the package was opened in transit, then `delivery_problem`. |
| Contents leaked or broken, no cause given (rule A) | `delivery_problem`; `quality_problem` only if the reviewer blames the product. |
| Ordered color unavailable, shop offered another, buyer agreed and gives an opinion | Label the opinion (usually `positive`). Without any opinion: `rejected` (rule C). |
| Only about the return process or the marketplace rules | `rejected`. |
| Star rating disagrees with the text | Ignore the rating; label the text. Ratings are never shown to the labeler. |

## Examples

These are real reviews from the training sources, quoted with their source id and labeled
by applying the rules above (shortened with "…" where long). No synthetic review text is
used. See the section "Real examples from the pool" below, which is filled in after labeling.

## Real examples from the pool

Quoted from `data/processed/labeled.csv` (id = pool id; long texts cut with "…").

| id | lang | label | text | rule applied |
|---|---|---|---|---|
| ksd_kas024012kas | kz | positive | Рахмет, ойымдағыданда жақсы болып шықты, өте сапалы ойыншық, уақытылы жеткізу. | praise, no complaint |
| ksd_kas026738kas | kz | positive | Мен таңдаған түсі болмады, бірақ хабарласып басқа түстерін ұсынды. Көк түсін таңдадым, сапасы жақсы… | color unavailable, buyer agreed |
| ksd_kas010577kas | kz | positive | Рахмет, өте ұнады, тек 2 күн кешігіп келді. | lateness explicitly minimized ("тек") |
| ksd_kas008869kas | kz | positive | Жақсы, сапалы екені көрініп тұр. Уакытынан 2 күн кешігіп келді. | praise + 2-day delay without complaint (rule B) |
| ksd_kas011785kas | kz | delivery_problem | Тауар сапалы, жақсы. Жеткізу қызметі өте нашар, айтқан уақытынан 8 кешігіп келді… | delay is the complaint: 8 days, "өте нашар" (rule B) |
| ksd_kas025097kas | kz | quality_problem | Өте жеңіл, суреттегіге сай келмейді. Өте нашар. | same item, differs from photo |
| ksd_kas018476kas | kz | delivery_problem | Стақаны сынып келді. Алуға кеңес беремін. Ұнады. | arrived broken, no cause given (rule A) |
| wb_8794 | ru | delivery_problem | Получила духи, разбитый флакон пустой… | arrived broken, no cause given (rule A) |
| wb_24609 | ru | quality_problem | …доставку, она тут не причём. Упаковка товара была отличная, только сам товар изначально был повреждён, заводская упаковка не повреждена… | damage, but reviewer rules out transport (rule A) |
| wb_10424 | ru | positive | Набор кастрюль хороший, но пришли немного с браком: вмятина на крышке, царапина на одной из кастрюль. Не критично… | small flaw accepted (rule B) |
| ksd_kas025963kas | kz | wrong_item | Суреттегі шатер келмеді. Төртбұрышты үй келді. Біз таңдаған басқа еді. | different model received |
| ksd_kas026915kas | kz | wrong_item | Бәрі жақсы, ұнады! Мен тапсырыс берген түс емес, басқа түсін беріп жіберген. | different color than ordered |
| ksd_kas004250kas | kz | wrong_item | Жақсы набор, сапасы бағасыға сай. Ұзын головка жетіспейді. Тамаша. | missing part |
| wb_10124 | ru | delivery_problem | Этот товар доставлен не был, я его не получила. Кто отметил, что товар доставлен?… | not delivered |
| wb_26176 | ru | delivery_problem | …при вскрытии транспортировочного пакета обнаружили, что крышка с трещиной, содержимое немного высыпалось… | damage found in transport bag |
| wb_13652 | ru | delivery_problem | …Что за упаковка? Почему вскрыта??? Не хватает двух деталей… | package opened + missing items |
| wb_10317 | ru | quality_problem | Кастрюли пришли с задержкой… а во вторых данный товар не соответствует фото карточки товара… | two complaints; product mismatch stressed most |
| wb_12266 | ru | wrong_item | …Заказывала синий, красный, а пришли не такие совсем. И размер меньше второй машинки | different colors than ordered |
| wb_8631 | ru | wrong_item | …Вместо трёх штук пришло две… | wrong quantity |
| wb_23469 | ru | ambiguous | Я сильно расстроена на самом деле, я больше всего ждала это белье… я вот теперь не знаю что делать… | dissatisfied, no reason given |
| wb_3449 | ru | rejected | Здравствуйте, вы когда собираетесь проверить заявку на возврат, почему так долго… | only about the return process (rule C) |
| ksd_kas014865kas | kz | rejected | Әлі құрған жоқпын, Құрастыруға сұраған 6000т қимай отырмын. Құрғанда жазамын. | no opinion yet (rule C) |
