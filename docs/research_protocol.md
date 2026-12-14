# Provisional research protocol

M1.1 establishes the repository and CPU development environment. All experiments
below are planned. The project has recorded no experimental results.

1. Evaluate model accuracy and confidence on the same questions at each
   checkpoint. Specify answer scoring and the output-derived confidence
   measure before using the test set.
2. Extract hidden activations from selected transformer layers. Record the
   token position, pooling rule, prompting and decoding settings.
3. Fit logistic regression to predict answer correctness. Fit any feature
   preprocessing and probe parameters on the training split. Select layers
   and tune hyperparameters using validation questions only.
4. Compare output confidence, a frozen source-checkpoint probe and a probe
   retrained on each target checkpoint. Carry over frozen preprocessing and
   probe parameters together. Include a question-only baseline to measure
   what the prompt alone predicts.
5. Repeat across successive checkpoints in a verified post-training lineage.
   Record model and dataset revisions, correctness label balance and the
   training stage represented by each checkpoint.
6. Report accuracy, mean confidence, expected calibration error (ECE),
   Brier score, AUROC and probe transfer gaps. Prespecify ECE binning and
   report the AUROC gap as retrained minus frozen AUROC on the same target
   checkpoint and test questions.

## Controls

- Keep training, validation and test questions disjoint across checkpoints.
  Audit for duplicates and near-duplicates between splits.
- Fix the question identities in each test set across checkpoints while
  scoring each checkpoint's own answers. Calculate paired comparisons
  using the common question identities.
- Use multiple random seeds and record them. Evaluate on a second dataset
  with the split and model-selection rules set before final test evaluation.
- Report uncertainty intervals, for example using paired resampling of
  test questions for checkpoint differences. Report variation across seeds.
- Log negative and inconclusive results explicitly, including missing
  checkpoint coverage or conditions where AUROC cannot be estimated.
