# BioXAI: Explainable AI for Biological Sequence Analysis

[![Python](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)](https://pytorch.org/)

A modular framework for explainable AI in biological sequence analysis, integrating protein language models (PLMs), causal inference, and sparse autoencoders (SAEs) to provide transparent insights into protein function.

## 🚀 Features

- **Protein Language Models (PLMs)**
  - Support for multiple PLMs: ESM2, ESM1b, ProtBERT, ProtT5, TAPE, and UniRep
  - Unified interface for model loading and embedding extraction
  - Easy integration with downstream tasks

- **Sparse Autoencoders (SAEs)**
  - Matryoshka structure for hierarchical feature interpretation
  - Progressive reconstruction capabilities
  - Feature importance tracking
  - Automatic feature pruning

- **Causal Inference**
  - Integration with structural causal models
  - Feature importance through intervention
  - Transparent decision-making process

## 📦 Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/BioXAI.git
cd BioXAI

# Install dependencies
pip install -r requirements.txt
```

## 🏗️ Project Structure

```
BioXAI/
├── README.md
├── requirements.txt
├── configs/
│   └── config_ci.yaml
├── codes/
│   ├── baseline.py
│   ├── causal_inference.py
│   ├── example_codes/
│   │   ├── plm_example.py
│   │   └── plm_sae_example.py
│   ├── path/
│   └── utils/
│       ├── baselines.py
│       ├── data.py
│       ├── evaluation.py
│       ├── models.py
│       ├── plm.py
│       └── sae.py
```

## 🧪 Examples

### Using Protein Language Models

```python
from utils.plm import load_plm, get_protein_embedding

# Load a PLM
model, tokenizer = load_plm("protbert", cache_dir="~/.cache/huggingface/")

# Get protein embedding
embedding = get_protein_embedding(protein_sequence, tokenizer, model)
```

### Combining PLM with SAE

```python
from utils.sae import GlobalBatchTopKMatryoshkaSAE

# Configure and initialize SAE
sae = GlobalBatchTopKMatryoshkaSAE(cfg)

# Process PLM embeddings through SAE
output = sae(embedding)
```

## 🔍 PLM Support Contribution

### Overview
I have implemented a modular and extensible Protein Language Model (PLM) support module as an intermediate step towards our comprehensive protein analysis toolkit. This work enables the extraction of protein sequence embeddings from a variety of state-of-the-art PLMs and is designed for seamless integration with other modules, including datasets, sparse autoencoders (SAEs), and causal inference routines.

### Key Features
- **Unified PLM Interface**:
  - The core of the PLM support is in `codes/utils/plm.py`
  - Maps model names (e.g., protbert, esm2, esm1b, prott5, tape, unirep) to their respective loading and embedding extraction functions
  - Makes it easy to switch between different PLMs or add new ones in the future

- **Helper Functions**:
  - `load_plm(model_name)`: Loads the specified PLM and its tokenizer
  - `get_protein_embedding(model, tokenizer, sequence)`: Extracts embeddings from a protein sequence using the chosen PLM
  - These functions provide a simple API for downstream modules and scripts to obtain protein representations

- **Example Scripts**:
  - `codes/example_codes/plm_example.py`: Demonstrates loading a PLM and computing embeddings for a sample protein sequence
  - `codes/example_codes/plm_sae_example.py`: Shows how to use PLM-generated embeddings as input for the sparse autoencoder (SAE) routines

### Integration Guidelines

#### 1. With Datasets
The PLM support is decoupled from dataset management. As long as protein sequences are provided as strings, the PLM module will work without modification. When new datasets are added (e.g., via `codes/utils/data.py`), simply pass the extracted sequences to the PLM functions.

```python
from codes.utils.plm import load_plm, get_protein_embedding
# Assume 'sequence' is obtained from your dataset loader
model, tokenizer = load_plm("esm2")
embedding = get_protein_embedding(model, tokenizer, sequence)
```

#### 2. With Other Modules (e.g., SAE, Causal Inference)
The PLM embeddings can be directly fed into other analysis modules. See `plm_sae_example.py` for a working demonstration of passing PLM embeddings into the SAE module. This modular approach ensures that future additions (such as causal inference routines) can consume PLM outputs without any changes to the PLM code itself.

#### 3. Extending PLM Support
To add a new PLM:
1. Update the mapping in `plm.py`
2. Provide the appropriate loading and embedding extraction logic
3. The rest of the codebase and example scripts will remain compatible

### Usage
To test or demonstrate the PLM support and its integration with other modules:

```bash
python codes/example_codes/plm_example.py
python codes/example_codes/plm_sae_example.py
```

These scripts can be used as templates for integrating PLM-based embeddings with your own dataset loaders or analysis modules.

## 📚 Documentation

Detailed documentation for each component can be found in the respective module files:
- `utils/plm.py`: Protein Language Model interface
- `utils/sae.py`: Sparse Autoencoder implementation
- `causal_inference.py`: Causal inference methods

## 📋 Action Items

- [x] **PLMs**: Extend support for more PLMs (ESM2, ESM1b, ProtBERT, ProtT5, TAPE, UniRep)
- [ ] **Datasets**: Add support for additional biological datasets
- [ ] **Evaluation**: Implement comprehensive evaluation metrics for XAI methods
- [ ] **Simple Baselines**: Add baseline methods (SHAP, LIME, CAM) for comparison
- [ ] **Sparse Autoencoders**: Implement variations of SAEs (Matryoshka SAEs)
- [ ] **Causal Inference**: Develop intervention-based feature importance analysis
- [ ] **SAE+SCM**: Integrate SAE with Structural Causal Models for enhanced interpretability


## 🙏 Acknowledgments

- Implementation of Matryoshka SAE borrowed from [bartbussmann/matryoshka_sae](https://github.com/bartbussmann/matryoshka_sae)
- Hugging Face for their Transformers library and model hub
- All contributors and users of this project