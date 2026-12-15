# Data guide

A record is an ordered brand–reply pair. The supplied roles do not prove chronological order. The row identifier joins the files. All data use the fixed split of the revised manuscript.

| File | Unit and scope |
| --- | --- |
| records.csv | One row per eligible pair in the original study order, 42,289 rows |
| tokens.npz | Matching `record_id`, `brand` and `reply` arrays, one 32-position sequence per role and pair |
| generated_messages.csv | Text for the 30,000 generated training pairs, keyed by `record_id` |

## Fields

- `record_id` starts with OR for a source workbook row or SYN for a generated pair. A record does not identify a distinct customer.
- `source` is original or synthetic. The original designation means the row came from the supplied workbook. The original collection dates, identities of the posting accounts and annotation records were unavailable.
- `stance` uses 0 for favour, 1 for neutral or enquiry and 2 for against. These are provisional interpretations of the source codes. Generated labels follow the documented rules.
- `split` is train, validation or test. `source_group` denotes a connected component of normalised source texts. All members of a component remain in one partition. Generated rows have no source group.
- `generation_method`, `topic` and `contrast_group` describe generated examples when applicable. `label_review` records the status of the label.
- `brand_tweet` and `customer_reply` occur in the generated-text file. No original message strings are supplied.

The 17,373 source rows yielded 12,289 distinct eligible pairs after removing 18 records with invalid codes or empty text, 370 records with conflicting labels and 4,696 repeated copies. All 30,000 additional pairs have rule-derived labels, with 10,000 per class. Generation excluded exact same-role matches with source strings, including held-out texts, without consulting their labels.

## Neural inputs

The training vocabulary has 3,633 entries including padding (0) and unknown (1). The remaining IDs are training-derived. Texts are truncated or padded to 32 positions. Read the arrays with `numpy.load("data/tokens.npz", allow_pickle=False)`. Use `analysis/inputs.py` to verify the row alignment. The text vocabulary is excluded. Numerical encoding does not guarantee anonymisation.

## What can be reproduced

All labels, splits, model input IDs, fitted scores and predictions are included. Score-based evaluation and neural replay require no source messages. Refitting the lexical SVMs and rechecking source selection require the restricted inputs. Authorised users can reconstruct the three derived files with `python analysis/prepare_inputs.py restricted/Stance_Corpus_42289.csv new_inputs` from the repository root.
