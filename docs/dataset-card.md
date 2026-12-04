# Synthetic execution datasets, version 1

[Project overview](../README.md) · [Frozen protocol](../experiments/protocol.json) · [Model card](model-card.md) · [Results and limitations](../reports/training.md)

The release contains seeded market returns, simulated manufacturing records, synthetic travel reservations and bounded software arithmetic fixtures. Every record and fixture was generated or authored for this project. There are no customer conversations, external financial observations, live credentials, real bookings, industrial control streams or teacher API outputs in this study. The industrial compiler projects a fixed list of fields, discards extras such as identifiers and rejects inconsistent transaction repeats. Travel adapters receive only their scenario's partner rules and public booking evidence.

## Population and assignment

The frozen manifest has 96 train, 32 validation and 96 test scenarios, evenly distributed among four domains within each split. Each group belongs to one split. The held-out groups are distinct market regimes, plant configurations, source contracts, and travel partners. Seeds reproduce synthetic cases within a group. Some tool instructions and action sequences are shared across groups by design. Generalization here means transfer to those held-out configurations inside a known family of workflows. No foundation-model pretraining corpus was available to audit.

Only quantitative, industrial and travel training scenarios contributed to parameter updates. Their 72 verified demonstrations produce 202 labeled state/action rows. The preference builder found 104 strictly lower-reward alternatives, each compared at the same public state using a common continuation policy. Repetition from shared workflow steps is retained in the measured training distribution. There are 173 distinct SFT observations and 100 distinct preference rows. Changing this weighting would constitute a new experiment.

Every frozen scenario was solved by the reference and replayed. Seven unique public turns occur in both train and test. No complete reference path appears in both splits when action order is normalized. Within the 96 test scenarios, 95 complete reference paths are distinct. Shared templates limit how strongly these results predict performance on newly designed tasks. The similarity audit also compares complete public observation sequences within each domain using word trigrams. [Training data manifest](../experiments/release/data.json) · [Split overlaps](../experiments/release/overlap.json) · [Similarity and replay measurements](../reports/data-integrity.json)

## Access, permitted use and governance

The private repository supplies the project-authored synthetic data and generators for this research. No third-party operational dataset was incorporated or relicensed. Broader distribution of the project-authored materials is subject to the repository owner's permission. The upstream model has separate Apache-2.0 terms supplied with the study. Approval to use any future partner records, redistribution rights and retention requirements must be established for that source.

Separate training rows from hidden verifier material when exporting to a model provider. Store observed actions and public evidence in trajectory data. Keep policy functions, verifier code and source group mappings on the trusted research host. Re-evaluation on the release test set is descriptive. Select new hyperparameters on training or validation and freeze a new holdout before making new comparative claims.

