# BioXAI: Explainable AI for Biological Sequence Analysis

[![Python](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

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

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Implementation of Matryoshka SAE borrowed from [bartbussmann/matryoshka_sae](https://github.com/bartbussmann/matryoshka_sae)
- Hugging Face for their Transformers library and model hub
- All contributors and users of this project