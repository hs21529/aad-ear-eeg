# aad-ear-eeg
# Ear-EEG Auditory Attention Decoding

**Joint optimization of ear-EEG electrode configuration and decoder computational complexity for auditory attention decoding in neuro-steered hearing aids**

## Overview

Neuro-steered hearing aids aim to identify which speaker a listener is attending to from neural activity and use that information to guide speech enhancement. Auditory attention decoding (AAD) has achieved strong performance with high-density scalp EEG, but conventional scalp systems are poorly suited for everyday hearing devices because of their size, visibility, and electrode requirements.

Ear-EEG provides a more wearable sensing platform, but reduced spatial coverage and lower signal quality can decrease decoding performance. At the same time, more capable nonlinear decoders may recover information that simpler models fail to capture, at the cost of additional computation, memory, and potentially energy consumption.

This repository investigates these sensing-computation tradeoffs as a **joint engineering optimization problem**:

> **How should ear-EEG electrode configuration and decoder computational capacity be jointly selected to maximize practical auditory-attention decoding performance under wearable-device constraints?**

The objective is not simply to maximize decoding accuracy. The project seeks **Pareto-efficient sensing-computation designs** that balance AAD performance, electrode burden, and computational cost for eventual use in neuro-steered hearing devices.

---

## Research Objectives

The analysis focuses on two coupled design variables:

### 1. Ear-EEG sensing configuration

Reduced electrode counts improve wearability and decrease sensing hardware requirements, but can remove neural information useful for AAD.

Electrode subsets are therefore evaluated by both:

- **electrode count**, representing sensing burden; and
- **electrode configuration**, representing the spatial information retained by the reduced montage.

Model-specific electrode refinement is used to investigate whether the most informative electrode placement changes with decoder capacity.

### 2. Decoder computational complexity

Linear stimulus-reconstruction models provide an interpretable and computationally inexpensive baseline. Compact convolutional neural networks (CNNs) are used to test whether additional nonlinear modeling capacity can compensate for reduced sensing.

Computational burden is characterized primarily using:

- multiply-accumulate operations (**MACs**),
- model parameter count, and
- hardware measurements such as inference latency and energy for selected designs.

The final analysis considers sensing and computation jointly rather than optimizing either resource in isolation.

---

## Dataset

The project uses the **Ear-SAAD dataset** introduced by Geirnaert, Kappel, and Kidmose (2025). The dataset contains simultaneous scalp, around-ear, and in-ear EEG recordings during a two-speaker selective-attention task.

The dataset includes:

- 15 participants;
- six selective-attention trials per participant;
- two competing speech streams;
- 19 around-ear EEG channels; and
- 12 in-ear EEG channels.

The published study reported a mean **61.11% AAD accuracy for the full 12-channel in-ear montage using 60-second decision windows and a linear stimulus-reconstruction decoder**, illustrating the performance gap between wearable in-ear EEG and larger EEG systems. The dataset and original methodology are described in the source publication.

Dataset files are not redistributed by this repository. Preprocessed Ear-SAAD subject files are expected under:

```text
data/
└── published_preprocessed/
    └── preprocessedData/
        ├── dataSubject1.mat
        ├── dataSubject2.mat
        └── ...
```

**Reference**

Geirnaert, S., Kappel, S. L., & Kidmose, P. (2025). *A direct comparison of simultaneously recorded scalp, around-ear and in-ear EEG for neural selective auditory attention decoding to speech*. Scientific Reports, 15, 41655. DOI: 10.1038/s41598-025-25576-2.

---

## Methodology

### Linear AAD baseline

The baseline follows a backward stimulus-reconstruction approach. EEG is used to reconstruct the attended speech envelope, and auditory attention is classified by comparing the reconstructed envelope with the envelopes of the two competing speakers.

The current pipeline uses:

- participant-specific models;
- leave-one-trial-out cross-validation;
- EEG-to-speech lags from **0–400 ms**;
- Pearson correlation between reconstructed and true speech envelopes; and
- correlation-based classification of the attended speaker.

The reproduced full-montage in-ear baseline achieves approximately **61.3% mean AAD accuracy at a 60-second decision window**, closely matching the published 61.11% result.

### Electrode optimization

Reduced ear-EEG configurations are optimized within the development data rather than using the held-out test trial.

Candidate preprocessing follows:

```text
candidate electrode subset
        ↓
candidate-specific common-average reference
        ↓
trial normalization
        ↓
lagged EEG representation
        ↓
decoder training
        ↓
AAD evaluation
```

The joint optimization study focuses on representative sensing budgets spanning strongly reduced through full montages.

Model-specific local refinement is used to test whether electrode configurations optimized for nonlinear decoders differ from configurations selected using the linear baseline.

### Nonlinear decoding

A compact CNN architecture is being adapted from the backward speech-envelope reconstruction framework of Thornton, Mandic, and Reichenbach.

The architecture preserves EEG temporal and spatial structure through:

1. temporal convolution,
2. spatial convolution across electrodes,
3. depthwise temporal feature extraction,
4. pointwise feature mixing, and
5. reconstruction of the speech envelope.

Several predefined CNN capacity levels are evaluated rather than independently optimizing architecture size for every sensing condition. This preserves decoder computational capacity as an explicit engineering variable.

### Nested evaluation

Participant-specific nested leave-one-trial-out evaluation prevents test-trial information from influencing electrode selection or model training.

For each participant:

```text
6 total trials
│
├── 1 outer test trial
│     └── untouched during model and electrode selection
│
└── 5 development trials
      ├── 4 inner-training trials
      └── 1 inner-validation trial
           ↑
           repeated until each development trial
           has served once as validation
```

The development trials are used for electrode optimization, model selection, and training-duration estimation. After configuration selection, the final model is retrained on all five development trials and evaluated once on the untouched outer test trial.

The outer test trial is rotated until all six trials have served once as unseen test data.

### Practical AAD evaluation

Short decision windows are emphasized because a hearing device must respond to changes in listener attention substantially faster than the 60-second benchmark commonly used for offline AAD evaluation.

Final configurations are therefore evaluated across short and long decision windows, with particular emphasis on:

- **1 s**
- **2 s**
- **5 s**

Longer windows are retained for comparison with published Ear-SAAD results.

Mean expected switch duration (**MESD**) is additionally used to characterize the tradeoff between decoding reliability and responsiveness.

---

## Joint Sensing-Computation Optimization

Each candidate system can be represented as:

```text
electrode configuration
        +
decoder computational budget
        ↓
AAD performance
        +
computational cost
```

The final design space is evaluated using three primary dimensions:

| Dimension | Metric |
|---|---|
| Sensing burden | Number of electrodes |
| Computational burden | MACs |
| Decoding performance | AAD accuracy / MESD |

A design is considered **Pareto-efficient** when no other evaluated design simultaneously provides equal or better AAD performance with both lower sensing and computational burden.

Selected Pareto-efficient designs are intended for additional hardware-level evaluation using inference latency and energy per decision.

---

## Real-Time Translation

The offline optimization pipeline is being extended toward a streaming AAD demonstration using prerecorded Ear-SAAD data.

The intended streaming pipeline is:

```text
incoming EEG samples
        ↓
rolling EEG buffer
        ↓
causal / rolling normalization
        ↓
speech-envelope reconstruction
        ↓
rolling speaker correlations
        ↓
attended-speaker estimate
        ↓
simulated hearing-aid gain control
```

This stage also investigates replacement of whole-trial normalization with causal rolling normalization suitable for real-time inference.

The distinction between **offline decoding performance** and a **fully causal real-time implementation** is maintained throughout the project.

---

## Repository Structure

```text
aad-ear-eeg/
├── data/
│   └── dataset files and local data organization
│
├── results/
│   └── saved metrics, tables, and generated figures
│
├── src/
│   └── numbered analysis and visualization scripts
│
├── environment.yml
│   └── Python environment specification
│
├── LICENSE
│   └── MIT License
│
└── README.md
```

Scripts in `src/` are numbered according to their position in the analysis workflow.

Current core stages include:

```text
01_inspect_data.py
        ↓
02_linear_baseline.py
        ↓
electrode-selection / optimization analyses
        ↓
CNN and joint-optimization analyses
        ↓
figure generation and final analysis
```

---

## Installation

### 1. Clone the repository

```bash
git clone <repository-url>
cd aad-ear-eeg
```

### 2. Create the Conda environment

```bash
conda env create -f environment.yml
conda activate earaad
```

### 3. Add the Ear-SAAD dataset

Place the required preprocessed subject files in:

```text
data/published_preprocessed/preprocessedData/
```

The expected subject naming convention is:

```text
dataSubject1.mat
dataSubject2.mat
...
```

---

## Running the Analysis

### Inspect the dataset

```bash
python src/01_inspect_data.py
```

This step verifies the expected dataset structure, signal dimensions, and channel organization before model fitting.

### Reproduce the linear baseline

```bash
python src/02_linear_baseline.py
```

The baseline performs participant-specific leave-one-trial-out AAD evaluation using the full in-ear montage.

Results are written under the `results/` directory rather than modifying source data.

Additional optimization and CNN commands will be documented here as those pipeline stages are finalized.

---

## Current Status

### Implemented

- Ear-SAAD data inspection and loading
- participant-specific linear stimulus reconstruction
- leave-one-trial-out AAD evaluation
- replication of the published full in-ear linear baseline
- reduced-electrode analysis
- greedy electrode-selection workflow
- structured result export
- LISEF analysis and figure-generation workflow

### In progress

- compact CNN implementation
- predefined decoder-compute levels
- model-specific electrode refinement
- nested joint sensing-computation optimization
- MAC and model-complexity profiling
- short-window AAD and MESD analysis
- Pareto-frontier analysis
- streaming AAD demonstration
- real-time normalization and hardware profiling
- interactive design-selection interface

---

## Key References

**Ear-SAAD dataset and benchmark**

Geirnaert, S., Kappel, S. L., & Kidmose, P. (2025). *A direct comparison of simultaneously recorded scalp, around-ear and in-ear EEG for neural selective auditory attention decoding to speech*. Scientific Reports, 15, 41655. DOI: 10.1038/s41598-025-25576-2.

**Compact nonlinear speech-envelope decoding**

Thornton, M., Mandic, D., & Reichenbach, T. (2022). *Robust decoding of the speech envelope from EEG recordings through deep neural networks*. Journal of Neural Engineering, 19, 046007. DOI: 10.1088/1741-2552/ac7976.

**Linear and nonlinear decoding with wearable ear-EEG**

Thornton, M., Mandic, D. P., & Reichenbach, T. (2025). *Comparison of Linear and Nonlinear Methods for Decoding Selective Attention to Speech From Ear-EEG Recordings*. IEEE Access, 13, 127614–127625. DOI: 10.1109/ACCESS.2025.3590490.

---

## Reproducibility

To reduce information leakage and maintain reproducible comparisons:

- complete trials are kept separate during cross-validation;
- outer test trials are not used for model or electrode selection;
- preprocessing rules are held constant across comparable conditions;
- random seeds are fixed where stochastic model training is used;
- intermediate and final results are stored separately from source data; and
- computational cost is evaluated explicitly rather than inferred solely from decoding accuracy.

Exact experimental settings and software dependencies are maintained in the source code and environment specification.

---

## License

Source code in this repository is released under the **MIT License**.

The Ear-SAAD dataset and third-party research materials remain subject to their respective licenses and terms of use.
