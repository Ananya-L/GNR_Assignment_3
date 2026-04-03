# Assignment 3 Report Template

## Title

Reimplementation and Comparison of Deep Residual Learning for Image Recognition (ResNet-18)

Official repository used for comparison: https://github.com/KaimingHe/deep-residual-networks

## Assignment Context

- This is an individual assignment.
- The selected paper should be within the allowed 2015-2020 range, unless the blog is rewritten to fit the constraint.
- The implementation must be from scratch, then compared against the official implementation.
- The experiment should use a toy dataset or a small subset of the dataset.
- The report should focus on the insights gained during reproduction, not only the final accuracy.

## 1. Introduction

- Why residual learning matters
- The vanishing-gradient problem in deep networks
- High-level idea of skip connections

## 2. Paper Summary

- Conference: CVPR 2016
- Main contribution: residual blocks instead of plain stacked layers
- Why deeper networks became easier to optimize

## 3. Architecture

- Input stem
- BasicBlock design
- Identity shortcut and projection shortcut
- Stage layout for ResNet-18: [2, 2, 2, 2]

## 4. From-Scratch Implementation

- What was implemented manually in PyTorch
- Differences between scratch code and torchvision reference
- How downsampling is handled
- Weight initialization choices

## 4.1 Official Implementation Reference

- Official repository: https://github.com/KaimingHe/deep-residual-networks
- State whether the reference run was performed directly from the official code or recorded from the official release/model files
- Explain any differences in framework, dataset scale, or preprocessing between the official implementation and the toy/small-dataset experiment
- Clarify how the comparison remains fair despite those differences

## 5. Experimental Setup

- Dataset: CIFAR-10 or subset of CIFAR-10
- Train/validation split
- Optimizer: SGD with momentum
- Learning-rate schedule
- Batch size, epochs, and augmentation

## 6. Results

Insert your own measured results here after running the code. The main comparison should be scratch vs official implementation; torchvision can be included as a sanity baseline.

| Model                | Params | Best Val Acc | Time (s) |
| -------------------- | -----: | -----------: | -------: |
| Scratch ResNet-18    |        |              |          |
| Official ResNet-18   |        |              |          |
| Torchvision baseline |        |              |          |

Add plots for:

- training accuracy vs epoch
- validation accuracy vs epoch
- training loss vs epoch
- validation loss vs epoch

## 7. Discussion

- Whether the scratch implementation matches the reference behavior
- Observed performance gap, if any
- Effect of skip connections on optimization
- Practical issues during reproduction
- Any caveats caused by toy data, dataset subset size, or implementation differences from the official repo

## 8. Conclusion

- What was reproduced successfully
- What remains approximate due to toy-dataset experimentation
- Key learning from implementing the paper from scratch

## 9. Appendix

- Link to repository
- Runtime environment
- Any notes on submission procedure

## 10. Submission Checklist

- Paper selected from the allowed year range
- Blog submitted
- Scratch implementation committed to GitHub
- Official implementation compared on the same toy/small dataset setting
- Individual report completed
- TA collaborator request handled before deadline
- Final report includes metrics, plots, and comparison discussion
- Repository contains the reproducible code used for the experiment
