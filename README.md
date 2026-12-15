# BiGCA · Customer stance in online brand conversations

Research materials for **Modelling customer stance in online brand conversations using bidirectional gated alignment**, by Bilal Abu-Salih.

BiGCA represents the brand message and customer reply with a shared convolutional encoder, aligns tokens in both directions and learns how much of each original feature to retain. The experiment evaluates favourable, neutral and opposing stances. All 12 classifiers use the same partition.

[Architecture](visuals/figures/04_architecture.pdf) · [Performance](analysis/outputs/performance.csv) · [Data guide](data/README.md) · [Figure sources](visuals/README.md)

## Reproduce the comparison

Use Python 3.12 in a fresh virtual environment. Run these commands from the repository root.

~~~sh
python -m pip install -r requirements.txt
python reproduce.py
~~~

The script checks the file digests, links each validation and test record to its scores, fits the calibration models on grouped validation folds, reproduces the test metrics and paired intervals, and runs the seed 42 network on all test pairs. It checks the attention matrices and gate values used in the paper. Set aside a few minutes for the 5,000 bootstrap draws. The checks use temporary directories.

To regenerate all ten illustrations as part of the verification, use `python reproduce.py --figures`. To keep freshly rendered files, run `python visuals/figures.py` in a working copy. The original vector PDFs, SVGs and 400 dpi PNGs are under [visuals/figures](visuals/figures/). Font and renderer versions can change the files' bytes. Use a clean checkout for the checksum checks.

## Study data

| Partition | Source pairs | Rule-generated pairs | Total |
| --- | ---: | ---: | ---: |
| Training | 8,644 | 30,000 | 38,644 |
| Validation | 1,218 | 0 | 1,218 |
| Test | 2,427 | 0 | 2,427 |
| **Total** | **12,289** | **30,000** | **42,289** |

[records.csv](data/records.csv) contains the labels, groups, origin and partition of every record. [tokens.npz](data/tokens.npz) holds the exact neural input IDs for both roles. [generated_messages.csv](data/generated_messages.csv) contains the 30,000 rule-generated training pairs. Source message text, the source workbook and the token-to-word mapping are withheld. Token sequences are pseudonymous and may still disclose patterns. Keep these materials restricted to authorised researchers. The study data have not been cleared for public distribution.

## Results and scope

| Classifier | Accuracy (%) | Macro precision (%) | Macro recall (%) | Macro F1 (%) |
| --- | ---: | ---: | ---: | ---: |
| BiGCA | 92.91 | 94.08 | 91.40 | 92.22 |
| Calibrated pooled CNN | 93.24 | 93.53 | 91.93 | 92.46 |
| Calibrated BiGCA | 93.33 | 93.62 | 92.02 | 92.55 |
| Lexical calibration | 93.41 | 93.63 | 92.16 | 92.65 |

Paired intervals for the differences in macro F1 include zero. The estimates concern the original test partition, which had been examined previously. See the [analysis plan](analysis/analysis_plan.md), [paired comparisons](analysis/outputs/differences.csv) and [class-specific results](analysis/outputs/per_class.csv).

## Find the evidence

| Manuscript item | Files |
| --- | --- |
| Tables 1 and 2, Australian service brands and selection | [Screen](visuals/data/source_screen.csv), [mentions](visuals/data/brand_references.csv), [domains](visuals/data/brand_domains.csv), [selection code](visuals/brand_audit.py) |
| Table 3, partition and stance counts | [Records](data/records.csv), [component checks](analysis/outputs/source_diagnostics.csv) |
| Table 4, all classifiers | [Performance](analysis/outputs/performance.csv), [predictions](analysis/outputs/predictions.csv) |
| Table 5, class-specific performance | [Confusion counts](analysis/outputs/confusion.csv), [metrics](analysis/outputs/per_class.csv) |
| Figures 1–10 | [Captions](visuals/Captions.txt), [drawing code](visuals/figures.py), [worked example](visuals/trace.py) |
| Model, training and calibration | [Network](analysis/train.py), [training histories](analysis/scores/fit_logs.json), [calibration](analysis/calibrate.py), [evaluation](analysis/evaluate.py) |

## Optional refitting

The default replay uses NumPy and the archived scores for all 40 neural fits and three fitted SVMs. The seed 42 checkpoint permits an independent inference check. For neural refitting, install PyTorch 2.10.0 with CPU support and run the following commands separately.

~~~sh
python analysis/train.py data check
python analysis/train.py data all
~~~

The second command trains the four neural models with ten initialisations each. It writes fresh scores to `analysis/refit/` and skips completed neural fits. Start with an empty refit directory for a new run. Optimisation can vary by hardware and thread count.

Investigators with authorised copies of the study CSV and workbook may also run the text-level checks below. Keep both files outside tracked directories. The first command verifies the source screen, generation rules and original input construction. The second command refits the lexical SVMs and checks the saved neural checkpoint using the original texts.

~~~sh
python reproduce.py --study restricted/Stance_Corpus_42289.csv --workbook restricted/brand_customer_dataset.xlsx
python analysis/train.py restricted/Stance_Corpus_42289.csv check
~~~

Use `python analysis/train.py restricted/Stance_Corpus_42289.csv all` to refit the complete set of base models. For an independent analysis of those fits, copy the analysis scripts into a new directory, place the new validation and test NPZ files under its `scores/` directory, and run `calibrate.py` then `evaluate.py` there. Keep the archived study scores intact.
