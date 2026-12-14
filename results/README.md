# Numerical summaries for the CLGSI experiments

The table numbers below refer to **When Does Near-Zero Weighting Help? Localized Gradient Reweighting for Multimodal Sentiment Analysis**. The main training entry point covers the primary comparison on CMU-MOSI and CMU-MOSEI. The supplementary material describes other protocols.

| File | Scope | Location |
| --- | --- | --- |
| [primary_reported_metrics.csv](primary_reported_metrics.csv) | Author-reported test means and sample standard deviations for three of the four primary test groups | Table I |
| [reported_aggregates.json](reported_aggregates.json) | Machine-readable view of the released test summaries and Has0 validation controls | Table I and Table S4 |
| [validation_runs.json](validation_runs.json) | Seven validation metrics for 12 selected runs | Table S3 |
| [component_validation_runs.json](component_validation_runs.json) | 18 validation controls and within-seed differences | Table S4 and its continuation |
| [analysis_counts.json](analysis_counts.json) | Validation totals, validation region margins and training gate counts | Tables S2 and S5 (validation only), Section S3.2 |
| [training_protocol.json](training_protocol.json) | Primary batch schedules, seeds, checkpoint rule and loss settings | Section IV-B, Section S14.1 and Tables S17–S18 |

## Provenance and limits

The primary CSV contains the three released groups from the reported Table I source summary. The JSON reproduces the same rows. The other four data files describe validation results or the training protocol.

The current CMU-MOSI LCTW test row is withheld. The author-checked run summaries and a historical evaluation linked to the validation checkpoints give different results. The correspondence between them is unconfirmed. The validation entries refer to their own selected checkpoints.

[The previous summary](history/de7c9d9_reported_aggregates.json) retains the original bytes and earlier table numbering for historical reference.

## Reading the metrics

Classification scores in run-level files are fractions. Table I, Table S3 and the primary test summary use percentages. MAE and correlation remain on their original scales. Sample standard deviations use the number of runs minus one. Component differences are control minus full LCTW, paired by seed. For classification they are reported in percentage points.

Has0 treats zero as nonnegative. Non0 excludes zero labels and uses a strictly positive threshold. Near-zero counts use absolute unweighted CLGSI predictions below 0.25. Training counts include repeated presentations across epochs.

Run `python results/verify_results.py` from the repository root. This checks the reported summary against the CSV, the preserved historical summary and the declared omission, validation summaries, component statistics, counts and schedules. It cannot establish the provenance of a historical run or regenerate its predictions. The training entry point does not export every historical diagnostic.
