# Data audit

Generated: 2026-12-18T21:09:28.521548+00:00

Test file: `data/test/test.csv` · sha256: `7d393ab0ed4d9818f4fb227506e8b9d4a7694f5bc31fe45a33cd913da5976397`

| check | status | detail |
|---|---|---|
| train_utf8 | **PASS** | data/processed/train.csv |
| train_missing_columns | **PASS** | [] |
| train_empty_text | **PASS** | [] |
| train_duplicate_ids | **PASS** | [] |
| train_bad_language | **PASS** | [] |
| train_bad_label | **PASS** | [] |
| train_label_id_mismatch | **PASS** | [] |
| validation_utf8 | **PASS** | data/processed/validation.csv |
| validation_missing_columns | **PASS** | [] |
| validation_empty_text | **PASS** | [] |
| validation_duplicate_ids | **PASS** | [] |
| validation_bad_language | **PASS** | [] |
| validation_bad_label | **PASS** | [] |
| validation_label_id_mismatch | **PASS** | [] |
| train_normalized_duplicates | **PASS** | 0 groups |
| train_near_duplicates | **PASS** | 0 pairs with ratio >= 90 |
| validation_normalized_duplicates | **PASS** | 0 groups |
| validation_near_duplicates | **PASS** | 0 pairs with ratio >= 90 |
| train_val_group_overlap | **PASS** | 0 shared group_id |
| train_val_author_overlap | **UNVERIFIED** | author_id known for only 0% of train rows (sources publish no author ids) |
| train_val_text_overlap | **PASS** | 0 near/exact pairs across train and validation |
| train_val_personal_data | **PASS** | 0 pattern hits (phones, emails, order numbers, URLs) |
| validation_has_all_classes | **PASS** | [] |
| test_utf8 | **PASS** | /Users/adilkhankaldybekov/Downloads/DeepLearningKBTUAutumn/data/test/test.csv |
| test_missing_columns | **PASS** | [] |
| test_empty_text | **PASS** | [] |
| test_duplicate_ids | **PASS** | [] |
| test_bad_language | **PASS** | [] |
| test_bad_label | **PASS** | [] |
| test_label_id_mismatch | **PASS** | [] |
| test_size | **PASS** | 148 rows (need >= 100) |
| test_languages | **PASS** | ['kz', 'mix', 'ru'] |
| test_normalized_duplicates | **PASS** | 0 groups |
| test_near_duplicates | **PASS** | 0 pairs with ratio >= 90 |
| test_vs_train | **PASS** | test rows matched: 0 (FAIL 0, WARN 0 with < 5 words); pairs exact 0, normalized 0, near 0 |
| test_vs_validation | **PASS** | test rows matched: 0 (FAIL 0, WARN 0 with < 5 words); pairs exact 0, normalized 0, near 0 |
| test_vs_pool | **WARN** | test rows matched: 2 (FAIL 0, WARN 2 with < 5 words); pairs exact 2, normalized 2, near 2 |
| test_vs_kazsandra_all_domains | **WARN** | test rows matched: 3 (FAIL 0, WARN 3 with < 5 words); pairs exact 2, normalized 2, near 80 |
| test_vs_wildberries_raw | **PASS** | test rows matched: 0 (FAIL 0, WARN 0 with < 5 words); pairs exact 0, normalized 0, near 0 |
| test_personal_data | **PASS** | no phones, emails, order numbers or URLs with parameters |
| test_possible_names_addresses | **WARN** | [('CAND_016', 'possible_name'), ('CAND_037', 'possible_name'), ('CAND_042', 'possible_name'), ('CAND_096', 'possible_name'), ('CAND_096', 'possible_name'), ('CAND_102', 'possible_name'), ('CAND_116', 'possible_name'), ('CAND_116', 'possible_name'), ('CAND_118', 'possible_name'), ('CAND_118', 'possible_name'), ('CAND_118', 'possible_name'), ('CAND_120', 'possible_name'), ('CAND_120', 'possible_name'), ('CAND_121', 'possible_name'), ('CAND_122', 'possible_name'), ('CAND_123', 'possible_name'), ('CAND_123', 'possible_name'), ('CAND_124', 'possible_name'), ('CAND_125', 'possible_name'), ('CAND_125', 'possible_name'), ('CAND_127', 'possible_name'), ('CAND_127', 'possible_name'), ('CAND_129', 'possible_name'), ('CAND_129', 'possible_name'), ('CAND_133', 'possible_name'), ('CAND_133', 'possible_name'), ('CAND_133', 'possible_name'), ('CAND_134', 'possible_name'), ('CAND_134', 'possible_name'), ('CAND_138', 'possible_name'), ('CAND_142', 'possible_name'), ('CAND_142', 'possible_name')] |
| test_language_groups_n>=20 | **PASS** | {'kz': 63, 'mix': 25, 'ru': 60} |

## Distributions (label x language)

### train

```
{
 "kz": {
  "delivery_problem": 42,
  "positive": 622,
  "quality_problem": 535,
  "wrong_item": 36
 },
 "mix": {
  "delivery_problem": 1,
  "positive": 3,
  "quality_problem": 3,
  "wrong_item": 2
 },
 "ru": {
  "delivery_problem": 160,
  "positive": 241,
  "quality_problem": 510,
  "wrong_item": 198
 }
}
```

### validation

```
{
 "kz": {
  "delivery_problem": 10,
  "positive": 102,
  "quality_problem": 96,
  "wrong_item": 4
 },
 "mix": {
  "delivery_problem": 0,
  "positive": 1,
  "quality_problem": 1,
  "wrong_item": 1
 },
 "ru": {
  "delivery_problem": 24,
  "positive": 41,
  "quality_problem": 78,
  "wrong_item": 34
 }
}
```

### test

```
{
 "kz": {
  "delivery_problem": 10,
  "positive": 24,
  "quality_problem": 16,
  "wrong_item": 13
 },
 "mix": {
  "delivery_problem": 5,
  "positive": 6,
  "quality_problem": 8,
  "wrong_item": 6
 },
 "ru": {
  "delivery_problem": 9,
  "positive": 19,
  "quality_problem": 16,
  "wrong_item": 16
 }
}
```
