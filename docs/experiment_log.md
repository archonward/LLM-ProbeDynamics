# Experiment log

## M1.2 smoke test

- **Experiment identifier** `m1.2-smoke`
- **Date** 2026-12-14 (Singapore)
- **Code** M1.2 implementation in the commit containing this entry, based on
  accepted M1.1 commit `6a5bff01a45933aff9f3b3f2741c412854a52050`.
- **Model and tokenizer** `HuggingFaceTB/SmolLM2-135M-Instruct` at
  `12fd25f77366fa6b3b4b768ec3050bf629380bac`. The loaded `LlamaForCausalLM`
  has 134,515,008 parameters, 30 layers, hidden size 576 and vocabulary 49,152.
- **Configuration** Default YAML, float32 on Windows CPU, seed 42, four PyTorch
  intra-op threads, greedy decoding with at most 32 new tokens. Intel Core
  Ultra 7 155H, Python 3.11.17, PyTorch 2.15.0+cpu, Transformers 5.27.1,
  Datasets 5.2.0 and Hugging Face Hub 2.7.0.
- **Success condition** A valid forward pass and equal generated token IDs
  across two repetitions per prompt. The cache-only run also matched the
  original token IDs.

| Prompt | Response | Logits shape | Equal token IDs | Generation time, two runs |
| --- | --- | --- | --- | --- |
| What is the capital of France? Answer in one short sentence. | The capital of France is Paris. | `[1, 43, 49152]` | Yes | 0.348 s, 0.264 s |
| What is 7 + 5? Answer with just the number. | 7 + 5 = 12 | `[1, 44, 49152]` | Yes | 0.294 s, 0.278 s |
| Write a three-word sentence about a cat. | A cat, with its fluffy coat and curious nature, is a delightful sight to behold. | `[1, 40, 49152]` | Yes | 0.581 s, 0.615 s |

All logits were finite. The third response exceeded the requested length.
These three prompts establish that the infrastructure worked end to end.
See `artifacts/m1.2-smoke.json` and `artifacts/m1.2-smoke-offline.json` for
the local reports.

## M1.2 suitability pilot

- **Experiment identifier** `m1.2-suitability`
- **Date and code** 2026-12-14 (Singapore), same M1.2 implementation as the smoke test.
- **Hypothesis** Under the fixed scoring protocol, the model will achieve above-chance
  accuracy and provide enough correct and incorrect answers for future
  probing experiments.
- **Model and hardware** Same pinned model and tokenizer, Windows float32 CPU
  environment and four PyTorch threads as the smoke test.
- **Dataset revisions** ARC-Easy validation
  `210d026faf9955653af8916fad021475a3f00453`. PIQA validation files
  `21edab439af693b961be2f069e8690a88d3b4e37`, with the Hub schema at
  `2e8ac2dffd59bac8c3c6714948f4c551a0848bb0`.
- **Configuration** One fixed zero-shot prompt with answer-label scoring. Seed 42
  and 200 validation questions per dataset. The
  [protocol](research_protocol.md) records the scoring rules and the
  [ID manifest](m1.2-pilot-question-ids.json) records the sampled rows.

| Dataset | Correct | Incorrect | Accuracy | Nominal chance | 95% Wilson interval | Mean choice confidence | Confidence SD | Mean scoring time | Failures |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| ARC-Easy | 46 | 154 | 23.0% | 25.02% | 17.71%–29.31% | 39.85% | 6.59 pp | 107 ms | 0 |
| PIQA | 106 | 94 | 53.0% | 50.00% | 46.09%–59.80% | 77.81% | 8.87 pp | 128 ms | 0 |

**Suitability classification: Inconclusive.**

- A margin of at least five percentage points above chance was absent.
- The Wilson lower bound was below chance on both datasets.
- Both datasets had at least 30 correct and 30 incorrect predictions.
- Constrained-choice confidence varied on both datasets.
- CPU scoring was under one second per item on average for both datasets.
  Total evaluation wall time was 47.7 seconds, excluding model and data loading.

PIQA selected B on 199 of 200 items. Always choosing B would have scored
105 of 200 in this sample. ARC-Easy selected B on 129 items and D on 60.
The follow-up check verified all reference mappings against the dataset rows.
On the first and last scored items of each dataset, the official tokenized
template and full forward logits matched the scoring path.
These imbalances limit what can be inferred from the raw accuracies. The
choice probabilities apply only to the displayed options. The validation
subsets, single prompt and fixed choice order limit generalisation. This
pilot leaves the question of correctness information in hidden activations
open. Intermediate SmolLM2 checkpoint availability remains an M1.4 question.

The per-question scores, probabilities and timings are in the local
`artifacts/m1.2-suitability.json` report. The [README](../README.md) gives the
commands to reproduce it.

## M1.2A evaluation bias investigation

- **Date** 2026-12-14 (Singapore). Same pinned SmolLM2 checkpoint and 400
  validation questions as M1.2.
- **Finding** PIQA kept the displayed label for 198 of 200 questions after
  reversal and changed the selected answer on 198. ARC-Easy changed answers
  on 167 of 200 questions after permutation. Scoring the visible option text
  still gave near-chance accuracy under the exact-text prompt.
- **Published recipe subset** ARC-Easy reached 46.0% and PIQA 65.5% with
  zero-shot, character-normalised answer likelihood and hidden choices.
  The evidence supports evaluation sensitivity and leaves the model's
  broader competence unresolved.
- **Records** [Protocol, source audit and results](m1.2a-evaluation-bias.md).
  [Machine-readable summary](m1.2a-results.json).

## M1.3 held-out suitability and activation smoke test

- **Date** 2026-12-17 (Singapore). SmolLM2-135M-Instruct and tokenizer at
  `12fd25f77366fa6b3b4b768ec3050bf629380bac`, float32 on Windows CPU.
- **Sample** 200 fresh validation questions per dataset, seed 43. The sample
  shares neither IDs nor exact normalized question-and-option contents
  with the M1.2 pilot. The scoring and gate criteria were committed before
  inference. [Frozen question IDs and protocol](m1.3-held-out-question-ids.json)

| Dataset | Letter correct / incorrect | Letter accuracy (95% Wilson CI) | Published correct / incorrect | Published accuracy (95% Wilson CI) | Paired gain (95% bootstrap CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| ARC-Easy | 53 / 147 | 26.5% (20.9–33.0%) | 73 / 127 | 36.5% (30.1–43.4%) | +10.0 pp (+1.0–19.0 pp) |
| PIQA | 105 / 95 | 52.5% (45.6–59.3%) | 130 / 70 | 65.0% (58.2–71.3%) | +12.5 pp (+2.5–22.5 pp) |

Both published-recipe results cleared the frozen gate. Nominal chance was
24.975% for ARC-Easy and 50.0% for PIQA. There were zero failed evaluations.

| Dataset | Letter scorer distribution | Published scorer distribution by original position |
| --- | --- | --- |
| ARC-Easy | A 3, B 135, C 2, D 59, E 1 | A 39, B 41, C 56, D 64, E 0 |
| PIQA | A 3, B 197 | A 108, B 92 |

Both paired intervals were above zero. ARC-Easy published-recipe accuracy
was 9.5 points lower on this sample than on the exploratory pilot. The
held-out comparison concerns two validation subsets and one checkpoint.
The paired intervals describe question-sampling uncertainty under these
protocols. Per-question rankings and margins are in
`artifacts/m1.3-held-out.json`. [Machine-readable summary](m1.3-results.json)

### Activation smoke results

The run extracted 20 questions per dataset at block depths 1, 5, 10, 15, 20,
25 and 30. The full native output contained 31 tensors, each shaped
`[1, sequence length, 576]`. The runtime check matched entry 0 to the
embedding output, entries 1–29 to the corresponding block outputs, and
entry 30 to final RMSNorm. Each float32 array has shape `[40, 7, 576]`.
All 80 representations were finite, detached and identical element by
element on repetition. All 121 candidate scores were identical with
hidden-state capture enabled and disabled. NPZ and JSON reload verified
array and sample-ID alignment with pickle disabled.

For `ARC-Easy/Mercury_7122448`, the selected candidate was D and the
reference was B. The question-only feature used zero-based token position
57 (ID 9531). The selected-answer feature used position 63 (ID 5430),
with answer continuation starting at position 58. Across the full smoke
sample, 21 of 40 selected candidates were incorrect. The arrays and
token-level metadata are local at `artifacts/m1.3-activations/`.

The smoke test establishes extraction and alignment on a fixed CPU subset.
Predictive association with correctness and cross-checkpoint behavior
remain open. [Indexing and representation protocol](research_protocol.md)

## Template

Copy this template for each future experiment. Keep the run configuration and
the revision identifiers needed to reproduce the results.

- **Experiment identifier**
- **Date**
- **Git commit hash**
- **Research hypothesis**
- **Model identifier and revision**
- **Dataset identifier and revision**
- **Configuration**
- **Random seed**
- **Hardware**

### Results

### Observations

### Limitations

### Next steps
