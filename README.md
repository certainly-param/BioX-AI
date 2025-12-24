# BioXAI: Explainable AI for Biological Sequence Analysis

[![Python](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)](https://pytorch.org/)

A modular framework for explainable AI in biological sequence analysis, integrating protein language models (PLMs), causal inference, and sparse autoencoders (SAEs) to provide transparent insights into protein function.

## Overview

BioXAI is a comprehensive toolkit designed to enhance interpretability and explainability in biological sequence analysis. The framework combines state-of-the-art protein language models with advanced interpretability techniques, including sparse autoencoders and causal inference methods, to enable researchers and practitioners to gain deeper insights into protein structure-function relationships.

## Features

### Protein Language Models (PLMs)
- **Multi-Model Support**: Integrated support for leading PLMs including ESM2, ESM1b, ProtBERT, ProtT5, TAPE, and UniRep
- **Unified Interface**: Standardized API for model loading and embedding extraction across different architectures
- **Downstream Integration**: Seamless integration with downstream analysis tasks and workflows

### Sparse Autoencoders (SAEs)
- **Matryoshka Architecture**: Hierarchical feature interpretation through nested autoencoder structures
- **Progressive Reconstruction**: Multi-level reconstruction capabilities for enhanced interpretability
- **Feature Analysis**: Comprehensive tracking and analysis of feature importance
- **Automatic Optimization**: Built-in feature pruning and optimization mechanisms

### Causal Inference
- **Structural Causal Models**: Integration with causal modeling frameworks
- **Intervention-Based Analysis**: Feature importance assessment through controlled interventions
- **Transparent Decision-Making**: Clear attribution of model decisions to biological features

### Baseline Methods
- **SHAP Integration**: SHapley Additive exPlanations for feature attribution
- **LIME Support**: Local Interpretable Model-agnostic Explanations
- **Grad-CAM**: Gradient-weighted Class Activation Mapping for visualization

## Installation

```bash
# Clone the repository
git clone https://github.com/certainly-param/BioX-AI.git
cd BioX-AI

# Install dependencies
pip install -r requirements.txt
```

### Requirements

- Python 3.8+
- PyTorch 2.0+
- Additional dependencies listed in `requirements.txt`

## Project Structure

```
BioXAI/
├── README.md
├── requirements.txt
├── configs/
│   └── config_ci.yaml
└── codes/
    ├── baseline.py
    ├── causal_inference.py
    ├── example_codes/
    │   ├── plm_example.py
    │   └── plm_sae_example.py
    └── utils/
        ├── baselines.py
        ├── data.py
        ├── evaluation.py
        ├── models.py
        ├── plm.py
        └── sae.py
```

## Usage Examples

### Protein Language Models

```python
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'codes'))
from utils.plm import load_plm, get_protein_embedding

# Load a PLM
model, tokenizer = load_plm("protbert", cache_dir="~/.cache/huggingface/")

# Extract protein embedding
protein_sequence = "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKK"
embedding = get_protein_embedding(protein_sequence, tokenizer, model, model_name="protbert")
```

### Sparse Autoencoders

```python
from utils.sae import GlobalBatchTopKMatryoshkaSAE
from omegaconf import DictConfig

# Configure and initialize SAE
cfg = DictConfig({...})  # Your configuration
sae = GlobalBatchTopKMatryoshkaSAE(cfg)

# Process PLM embeddings through SAE
output = sae(embedding)
```

### Causal Inference

```python
from codes.causal_inference import (
    get_baseline_embedding,
    compute_causal_difference,
    evaluate_candidate_tokens
)

# Compute baseline embedding
baseline_emb = get_baseline_embedding(sequence, tokenizer, model, device)

# Evaluate causal differences for candidate tokens
candidate_results = evaluate_candidate_tokens(
    sequence, tokenizer, model, candidate_range, device
)
```

### Running Example Scripts

```bash
# Example: Protein Language Model usage
python codes/example_codes/plm_example.py

# Example: PLM with Sparse Autoencoder integration
python codes/example_codes/plm_sae_example.py
```

## Documentation

Detailed documentation for each component is available in the source code:

- **`codes/utils/plm.py`**: Protein Language Model interface and loading functions
- **`codes/utils/sae.py`**: Sparse Autoencoder implementations, including Matryoshka SAE
- **`codes/causal_inference.py`**: Causal inference methods and intervention analysis
- **`codes/utils/baselines.py`**: Baseline interpretability methods (SHAP, LIME, Grad-CAM)
- **`codes/utils/data.py`**: Dataset loading and preprocessing utilities
- **`codes/utils/models.py`**: Model architectures and classifiers
- **`codes/utils/evaluation.py`**: Evaluation metrics and utilities

## Configuration

The framework uses Hydra for configuration management. Configuration files are located in the `configs/` directory. Example configuration files are provided for causal inference experiments and other workflows.

## Citation

If you use BioXAI in your research, please cite:

```bibtex
@software{bioxai2024,
  title = {BioXAI: Explainable AI for Biological Sequence Analysis},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/certainly-param/BioX-AI}
}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Matryoshka SAE implementation adapted from [bartbussmann/matryoshka_sae](https://github.com/bartbussmann/matryoshka_sae)
- Hugging Face for the Transformers library and model hub
- Contributors and users of this project

## Contact

For questions, issues, or contributions, please open an issue on the [GitHub repository](https://github.com/certainly-param/BioX-AI).