# Training expansion: nine subjects

Added MIT-BIH records 118, 209, 222 and 232 to training, keeping the original
five training records. Validation remains 105/108; reserved test remains
208/223 and has not been opened. This is still a custom educational subset.

| Training class | Original | Expanded |
| --- | ---: | ---: |
| N | 9428 | 16884 |
| S | 68 | 2138 |
| V | 1347 | 1364 |

There are now 20,386 eligible training windows. Validation still has exactly
4,328 eligible windows: 4,266 N, four S, and 58 V. The full unclassified table
has 24,725 complete windows; 11 F/Q windows are explicitly excluded from the
three-class model experiment, not from detection evaluation.

The prior five-subject feature tables, nine fitted baselines, CV, noise,
pipeline and error reports were moved into a timestamped folder under
`results/training_archives/`, alongside their study configuration and key
source files. Raw downloaded recordings and live sessions were not moved.

The RF/SVM/majority models were refitted from scratch using the same model
settings and feature definitions. No validation-guided hyperparameter search
or reserved-test evaluation was performed. This expansion itself is development
work undertaken after observing the first validation results.

`compare_training_expansion.py` verifies all of the following before comparing:

- Identical validation record/sample identities and target labels.
- Identical validation feature values.
- Identical model parameter definitions.

It writes the original/expanded metrics and counts, a provenance manifest and
`training_expansion.png` under `results/training_expansion/`. Open the script
and use the usual VS Code Run Python File menu to view the comparison without
retraining models again.

The RF with waveform and both RR features improved validation macro F1 from
approximately 0.424 to 0.511. S recall moved from 0/4 to 1/4. This is a modest
development improvement with extremely limited S validation support, not a
reliable performance claim. Other feature/model combinations can improve or
worsen; all nine comparisons are retained rather than reporting only a winner.

Current model files remain under `results/classification_baselines/`; these are
offline reference-centered experiments and are not loaded by the live monitor.
Next-RR features remain future-dependent. Classifier quality still needs work.

The training-subject CV script now uses nine folds (80 fits across its fixed
four feature sets and two models), with fresh fitting inside every fold.
Compare expanded CV results only with their own input manifest; archived
five-subject CV scores have a different training population.
