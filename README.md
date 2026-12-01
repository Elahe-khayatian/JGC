## Repository Description

This repository contains the experimental data and modified significance-testing code used in our analysis of neuronal activity for the paper entitled *“Directed Functional Connectivity of in Vitro Brain Cells.”*
## Repository Contents

-RealData: This folder contains the `Id.spk.txt.bz2` files comprising real neuronal culture data provided by Wagenaar et al. (2006):

Wagenaar, D. A., Pine, J., & Potter, S. M. (2006). An extremely rich repertoire of bursting patterns during the development of cortical cultures. *BMC Neuroscience, 7*, 11.

The folder also includes `.npy` files containing the adjacency matrices of representative networks reported in Section 3 of our paper. These files follow the naming convention `causal_binary_graph_Id_period_epoch.npy`, where:

- `Id` identifies the original experimental dataset (`Id.spk.txt.bz2`) used to generate the network.
- `period` specifies the recording period used for network inference.
- `epoch` indicates the number of training epochs used by Jacobian Granger Causality (JGC) to infer the network.
- Significancy-test.py: This file contains a modified implementation of the significance-testing function introduced by Suryadi et al. (2026):

  Suryadi, Chew, L. Y., & Ong, Y. S. (2026). Jacobian Granger causality for count and binary data with applications to causal network inference. *Scientific Reports, 16*, 3452.

## Modifications to the Significance-Testing Function

The original significance-testing function was modified to improve numerical stability and robustness when analysing continuous signed importance scores. The main modifications include:

- Handling NaN values in the input scores.
- Detecting negligible score variation to avoid degenerate significance tests.
- Adding a small numerical constant during Z-score normalization to prevent numerical instability.
- Introducing a small Gaussian perturbation (jitter) to mitigate singular or nearly singular covariance estimates during MCD fitting.
- Improving the robustness of MCD fitting through warning suppression, iterative adjustment of the support fraction, and a fallback covariance model for certain fitting failures.
- Retaining the original threshold-based identification of insignificant and weak scores, with an explicit Boolean-mask implementation for weak-score selection.

These modifications aim to reduce numerical failures and improve the reliability of significance testing when applied to real experimental data.
