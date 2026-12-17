# Provisional research protocol

## M1.2 infrastructure and exploratory pilot

The smoke test applies the official chat template and compares the token IDs of
two greedy generations per prompt. A separate forward pass validates finite
logits with shape `[batch, input tokens, vocabulary]`. Both checks use the
model and tokenizer at SmolLM2-135M-Instruct revision
`12fd25f77366fa6b3b4b768ec3050bf629380bac`.

| Dataset | Configuration and split | Pinned source |
| --- | --- | --- |
| ARC-Easy | `ARC-Easy`, validation, 570 rows | [allenai/ai2_arc @ 210d026faf9955653af8916fad021475a3f00453](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453/ARC-Easy) |
| PIQA | `plain_text` schema, validation, 1,838 rows | [ybisk/piqa loader @ 2e8ac2dffd59bac8c3c6714948f4c551a0848bb0](https://huggingface.co/datasets/ybisk/piqa/tree/2e8ac2dffd59bac8c3c6714948f4c551a0848bb0) and [authors' validation files @ 21edab439af693b961be2f069e8690a88d3b4e37](https://github.com/ybisk/ybisk.github.io/tree/21edab439af693b961be2f069e8690a88d3b4e37/piqa/data) |

Both datasets provide train, validation and test splits. The pilot reads only
the ARC-Easy validation Parquet and PIQA's upstream `valid.jsonl` and
`valid-labels.lst`, verifying both PIQA Git blob hashes. Reading the PIQA
files directly avoids executing the retired Hub dataset script. Each split
is sampled independently with Python 3.11 `Random(42).sample` without
replacement, then scored in original row order. ARC-Easy uses native IDs.
PIQA uses `validation:<zero-based row index>` at the pinned data revision.
Reserve the recorded questions from fine-tuning and confirmatory test sets.
[Pilot question IDs](m1.2-pilot-question-ids.json)

The same zero-shot instruction and official chat template apply to every
question. Options keep their original order and receive consecutive letters
starting from A, with reference labels remapped by position. For each
letter, the tokenizer must yield the same input prefix plus exactly one
distinct token when that letter is appended after the assistant marker.
Tokenization failures are recorded with the question ID. At the last input
position, select the highest raw answer-label logit and softmax over the
candidate logits. Ties select the first choice. The resulting confidence is
conditional on the displayed choices. Letter and option-order preferences
can influence the scores, and the results do not reproduce published
benchmarks run with other prompts or scoring methods.

The nominal chance rate is the mean of `1 / number of choices` across
scored items. Report 95% Wilson intervals, the mean and population standard
deviation of selected-choice confidence, and mean elapsed time for the
forward pass including logit validation and score calculation. Timing
excludes dataset loading, prompt tokenization and model loading.

For this engineering screen, a promising model has an accuracy margin of
at least five percentage points and a Wilson lower bound above chance on at
least one dataset per criterion, at least 30 correct and 30 incorrect on
one dataset, confidence standard deviation above `1e-6` on both, and mean
CPU scoring time at most one second per item on both. Failed rows make the
pilot inconclusive. A complete pilot is unsuitable under this protocol if
both accuracies are at or below chance, neither dataset has label balance,
or confidence variation fails the criterion. Other mixed results are
inconclusive.

## M1.3 held-out suitability protocol

The frozen sample contains 200 ARC-Easy and 200 PIQA validation questions,
sampled separately with Python `Random(43)` after excluding the M1.2 IDs.
Each sample is scored in original dataset row order. The M1.2 answer-letter
scorer and the zero-shot M1.2A published recipe use the same pinned
SmolLM2 checkpoint. The latter ranks candidate continuations by summed
conditional log likelihood divided by the candidate's character count.
This ranking score and its top-two margin are uncalibrated. Per-question
reports retain raw scores, predictions and correctness labels.

Report individual accuracies with 95% Wilson intervals and the paired
published-minus-letter accuracy difference with a 95% percentile bootstrap
interval. Use 10,000 question-pair resamples, with NumPy's generator seeded
with 4301 independently per dataset. The pre-scoring gate requires a
published-score accuracy margin of at least five percentage points above
nominal guessing, a Wilson lower bound above chance, and zero failures on
both datasets. The frozen data and criteria are recorded in commit
`7b488290e989908ff3d1eb1bc8d8d8d073faf556`.
[Held-out question IDs and frozen protocol](m1.3-held-out-question-ids.json)

## M1.3 activation extraction protocol

Use the first 20 frozen rows per dataset, in original dataset order, as
infrastructure samples. For the pinned Llama implementation, the full
Transformers 5.27.1 tuple contains the input embeddings at index 0, block
outputs at indices 1 through 29, and the final RMSNorm output at index 30.
Depth 30 is therefore represented by the normalized final stream. The
initial depths 1, 5, 10, 15, 20, 25 and 30 map to the same tuple indices.
Request those indices using native selective capture. A separate full-tuple
check observes embedding, decoder block and normalization outputs.
[Pinned Llama implementation](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/llama/modeling_llama.py)
[Pinned Transformers capture implementation](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/utils/output_capturing.py)

- **Question-only.** Take the last valid token of the exact published
  scoring prefix, which ends at the assistant marker. LightEval moves
  the marker's trailing whitespace into the scored continuation. Candidate
  text and reference labels are absent from this input. This representation
  may carry information about the difficulty of the question.
- **Selected answer.** Choose the highest-scoring candidate, with the
  first option breaking ties. Teacher-force the exact scored token sequence
  and take the last valid continuation token. The resulting vector includes
  the model-selected answer, including incorrect predictions. Reference
  labels are recorded separately. This feature supports post-answer
  monitoring.

The extractor handles one sequence per forward pass and can trim right
padding using a prefix attention mask. The smoke test uses unpadded inputs
and compares candidate scores with and without hidden-state capture at
absolute tolerances of `1e-5` for character-normalised scores and `1e-4`
for summed log likelihood. It stores only the final-token float32 vectors
at the requested depths.

Representations describe the model's computation at a particular token.
Later probes can test predictive associations with correctness. Causal
claims require separate evidence. All 400 held-out question IDs, including
the 40 activation samples, are excluded from future confirmatory test sets.

## Planned confirmatory research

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
