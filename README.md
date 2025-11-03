# Mitigating Catastrophic Forgetting in Continual Learning

A PyTorch implementation of **Task-Specific Sparse Weight Preservation (TSWP)**, a novel approach to mitigate catastrophic forgetting in continual learning through Fisher Information-based parameter identification and sparse weight storage.

## Overview

Catastrophic forgetting is a fundamental challenge in continual learning, where neural networks trained sequentially on multiple tasks suffer severe performance degradation on previously learned tasks. This project addresses this problem by proposing **TSWP**, which combines insights from Elastic Weight Consolidation (EWC) and parameter isolation techniques (PathNet, PackNet).

The method identifies which parameters are critical for each task using Fisher Information and stores sparse task-specific weights for use during inference, achieving superior memory efficiency compared to rehearsal-based approaches.

## Key Features

- **Fisher Information Computation**: Three methods implemented:
  - Empirical Fisher (0.1254 seconds)
  - True Fisher (1.0509 seconds)
  - Sampled Fisher (1.2343 seconds)

- **Continual Learning Approaches**:
  - Elastic Weight Consolidation (EWC)
  - Naive Replay
  - Task-Specific Sparse Weight Preservation (TSWP)

- **Comprehensive Evaluation**: Benchmarked on MNIST and CIFAR-100 datasets

## Performance Results

| Method | MNIST Accuracy | CIFAR-100 Accuracy | Memory Used |
|--------|----------------|-------------------|-------------|
| **Naive Replay** | 88.1% | 28.9% | 400-800 images/task |
| **EWC** | 96.0% | 37.1% | Fisher matrices/task |
| **TSWP** | 99.0% | 49.7% | 10-20% sparse weights/task |

### Key Insights

- **TSWP achieves highest accuracy** while maintaining minimal memory footprint
- **Sparse weight storage**: 10% for MNIST, 20% for CIFAR-100
- **Best trade-off**: Performance vs. memory efficiency compared to competing methods
- **All Fisher methods converge** at ~97% accuracy with 60% parameter retention


