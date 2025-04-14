# Explainable (XAI) for Biology

## Installation
`pip install -r requirements.txt`

## Files
- `utils:` This folder consists of utilities for loading datasets, protein language models (PLMs), and evaluation
- `causal_inference.py:` This is the causal inference method

## Action Items
- `Datasets:` Add support to other datasets
- `PLMs:` Add support to other Protein Language Models
- `Evaluation:` Add support to evaluate XAI methods
- `Simple Baselines:` Some simple baselines such as SHAP, LIME, CAM etc. cited in our midterm report
- `Sparse Autoencoders(SAEs):` Implement SAEs and its variations such as Matryoshka SAEs
- `Causal Inference:` Implement the causal inference approach to find the important features through intervention
- `SAE+Structural Causal Model (SCM):` Combine SAE with an SCM to further impose a causal structure