# Modelling customer stance in online brand conversations using bidirectional gated alignment

## Figures and data preparation

This supplement contains the ten figures in the revised article by Bilal Abu-Salih. Each figure is available in editable SVG, vector PDF and 400 dpi PNG formats. The manuscript uses a width of 6.4 inches. The SVG files use DejaVu Sans. The figure numbers correspond to Captions.txt. The numerical summaries contain no customer messages.

The figures can be redrawn from the included data files. In a working copy of this directory, use Python 3.12 and the packages listed in ../requirements.txt.

~~~sh
python -m pip install -r ../requirements.txt
python figures.py
~~~

## Verifying the source selection

The following optional command uses the restricted workbook and the private study CSV. It reconstructs the source screening decisions, checks the retained row numbers, texts and codes against the study file, and writes the descriptive tables. These two inputs are excluded from the supplement.

~~~sh
python brand_audit.py ../restricted/brand_customer_dataset.xlsx ../restricted/Stance_Corpus_42289.csv
~~~

- Table 1 uses source_screen.csv. A record can fail both the completeness and code checks. The rows headed “Removed for disagreement” and “Redundant copies” give the numbers excluded. The remaining rows give the successive totals.
- Table 2 uses brand_references.csv. Rows are source records containing the indicated handle. Pairs are eligible, distinct, normalised exchanges with that handle in any consistently labelled copy of the reply. Repeated mentions of the same handle within an exchange count once. A handle can occur alongside other handles. The stance applies to the exchange.
- brand_coverage.csv gives counts by partition and stance for the handles mentioned in at least 50 pairs, their sector groups and the overall sample. Sector counts use the union of the relevant handles. The cut-off is a display rule. Model inputs include eligible exchanges at all frequencies.
- brand_domains.csv reports a separate check on links in the brand field. Each domain includes its subdomains. Each eligible pair contributes once per matching domain across all of its consistent copies. source_checks.csv includes the counts of 5G references and the other diagnostic counts in the text. An account mention or domain name provides evidence of a textual reference. It cannot establish who authored a message, when the message was collected or whether the customer was located in Australia.

## Verifying the fitted example

The following optional commands use the analysis folder at the root of this repository. The second command uses the included numeric inputs. It reconstructs the saved network using NumPy, checks all 2,427 test predictions and class probabilities, and exports the weights used in Figs. 4 and 10. It does not retrain the model.

~~~sh
python prepare.py ../analysis
python trace.py ../analysis ../data
python figures.py
~~~

## Reading the figures

1. The questions about the refund illustrate how a common acknowledgement may express three different stances.
2. The bars show the distribution of stance in the 12,289 eligible source pairs. The first two rows partition the set by the presence of a standalone account mention in the reply before masking, regardless of the account’s frequency. This is a description of the source material within the one experiment.
3. The hypothetical component in panel (a) illustrates the grouping rule. Panel (b) uses source_diagnostics.csv. The 30,000 rule-generated training examples were added after the source split, as detailed in Section 3.4 and Table 3.
4. The token matrices in panel (a) and the gate in panel (b) come from the same fitted network and exchange as Fig. 10. The numerical files token_reply.csv and token_brand.csv have query tokens in rows and keys in columns. The first matrix is transposed for display. Indices in the diagram start at one. The highlighted cells correspond to reply token 21 and brand token 14. The file gate_21.csv gives the original and aligned feature, candidate, gate and output in each channel. In panel (c) the per-network probabilities are averaged before the scaled logarithm and subsequent calibration. The fitted additive model assigns zero weight to the reply-only SVM.
5. The curves average validation macro-F1 over ten initialisations per model. The checkpoint count uses the first validation maximum. The brand-only control appears in Table 4.
6. The mean of the ten scores and the score computed from the mean probabilities represent different quantities. Small vertical offsets separate coincident points.
7. The estimate is calibrated BiGCA minus the comparator. Intervals use 5,000 paired resamples of whole test components and unrounded scores.
8. The four types of changed decision appear in changes.csv. Codes 0, 1 and 2 correspond to favour, neutral and against. Three new errors share one normalised reply in the same connected component.
9. Each confusion matrix has source classes in rows and predicted classes in columns. Shading and percentages use the row total as the denominator.
10. The loan enquiry illustrates an individual disagreement. Its two attention maps come from the network fitted with seed 42. Panel (c) also reports the ensemble and calibrated probabilities. This example cannot establish the frequency of similar errors.

## Attention aggregation in Fig. 10

Each direction uses its own row-wise softmax over unpadded keys. For each query token we sum the attention mass over the tokens of the selected key segment. We then average over the query segment. Each row in attention_rb.csv and attention_br.csv sums to one within rounding.

The intervals below use zero-based token indices and an exclusive upper bound. Longer key segments can attract more total mass. Segment names describe the normalised texts. The summaries cannot establish why the ensemble assigned a particular label.

| Role | Segments in textual order |
| --- | --- |
| Brand | Greeting [0,3), response [3,6), loan topic [6,9), direct message request [9,14), sign-off [14,16) |
| Reply | Greeting [0,10), enquiry [10,18), department [18,22), location [22,26), thanks [26,28) |
