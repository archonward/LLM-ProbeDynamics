# Research context

**Working title**  
Investigating the Stability of Internal Correctness Probes Under Calibration Drift During Language Model Post-Training

This independent project may form the basis of a Computer Science Final Year
Project at the National University of Singapore. M0, the preliminary literature
review, is complete. Novelty remains provisional pending a comparison with
related work and an audit of available checkpoints.

## Motivation and questions

Post-training can change what a language model answers, how confident it is,
and the hidden activations available to a probe. Calibration measures how
closely assigned confidence matches observed correctness rates. A correctness
probe predicts whether an individual answer is correct from a representation
of that answer or its context. A score can rank correct answers above incorrect
ones even when its probability estimates are systematically too high. This
allows changes in calibration and changes in discrimination to be measured
independently.

**Primary question**  
As a model undergoes post-training, how well do linear correctness probes
retain their ability to distinguish correct from incorrect answers when model
confidence and calibration shift?

**Secondary questions**

- How do accuracy, mean confidence and calibration change across checkpoints?
- Does a frozen probe lose discrimination relative to a probe retrained on the
  target checkpoint or to the model's output-confidence baseline?
- How sensitive are the results to layer choice, random seed and dataset?
- How much predictive signal is available from the question alone?

## Potential supervisor relevance

- Bryan Hooi's work on model reliability, factuality and distribution shift
  overlaps with evaluating when confidence and probes degrade.
  [NUS research page](https://www.comp.nus.edu.sg/~bhooi/)
- Jiancong Xiao's work on statistical foundations for alignment,
  post-training and calibration overlaps with checkpoint comparisons and
  interpreting calibration changes.
  [NUS faculty profile](https://www.comp.nus.edu.sg/cs/people/xiaojc/)
- Min-Yen Kan's work in NLP and discourse representations overlaps with
  designing interpretable evaluations of internal activations.
  [NUS faculty profile](https://www.comp.nus.edu.sg/cs/people/kanmy/)

## Interpretation

Hidden activations are measurable numerical representations. Probe results
quantify predictive association for a particular model, dataset and feature
choice. Claims about consciousness, intentions, or causal use of a feature
fall outside the scope of this evaluation.
