import hydra
from omegaconf import DictConfig
import logging

import torch
import numpy as np

from codes.utils.plm import load_plm
from codes.utils.data import load_data
from codes.utils.evaluation import classifier

# TODO: need some fixes

def get_custom_extended_mask(attention_mask, input_shape, device, target_idx):
    """
    Create an extended attention mask of shape (batch_size, 1, seq_length, seq_length).
    For a given target token index, mask out (set to -1e9) all attention scores targeting that token.
    """
    batch_size, seq_length = input_shape
    # Create a mask that is 0 everywhere and set the entire row (for the target token) to -1e9.
    extended_mask = torch.zeros(batch_size, seq_length, seq_length, device=device)
    if seq_length > target_idx:
        extended_mask[:, target_idx, :] = -1e9
    # Return the extended mask with the appropriate singleton dimension.
    return extended_mask.unsqueeze(1)


def get_baseline_embedding(sequence, tokenizer, model, device):
    """
    Compute the baseline embedding using the model's normal forward pass.
    We use the [CLS] token embedding (first token) from the last hidden state.
    """
    inputs = tokenizer(sequence, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    cls_embedding = outputs.last_hidden_state[:, 0, :].squeeze().cpu().numpy()
    return cls_embedding


def get_intervened_embedding(sequence, tokenizer, model, target_idx, device):
    """
    Compute the embedding under intervention by applying our custom extended attention mask
    that masks all incoming connections to the token at target_idx.
    """
    inputs = tokenizer(sequence, return_tensors="pt").to(device)
    # Obtain the original attention mask and input shape
    attn_mask = inputs["attention_mask"]
    input_shape = inputs["input_ids"].shape  # (batch_size, seq_length)
    
    # Create the custom extended attention mask for the given target index
    custom_mask = get_custom_extended_mask(attn_mask, input_shape, device, target_idx)
    # Override the attention mask in the inputs with our custom mask
    inputs["attention_mask"] = custom_mask
    
    with torch.no_grad():
        outputs = model(**inputs)
    cls_embedding = outputs.last_hidden_state[:, 0, :].squeeze().cpu().numpy()
    return cls_embedding


def compute_causal_difference(sequence, tokenizer, model, target_idx, device):
    """
    Compute the causal difference D as the L2 norm between the baseline embedding and the intervened embedding.
    """
    baseline_emb = get_baseline_embedding(sequence, tokenizer, model, device)
    intervened_emb = get_intervened_embedding(sequence, tokenizer, model, target_idx, device)
    D = np.linalg.norm(baseline_emb - intervened_emb)
    return baseline_emb, intervened_emb, D


def evaluate_candidate_tokens(sequence, tokenizer, model, candidate_indices, device):
    """
    For a given protein sequence, evaluate the causal difference D for each candidate target token index.
    Returns a dictionary mapping each candidate token index to its D value.
    """
    results = {}
    for idx in candidate_indices:
        _, _, D = compute_causal_difference(sequence, tokenizer, model, idx, device)
        results[idx] = D
    return results


@hydra.main(config_path="../configs/", config_name="config_ci", version_base=None)
def main(cfg: DictConfig) -> None:
    # Set up device: use the first GPU from the config if available.
    device = torch.device(f"cuda:{cfg.gpus[0]}" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    # Load the PLM (and its tokenizer) using the provided configuration.
    model, tokenizer = load_plm(cfg.experiment.plm, cfg.paths.hf_cache_dir)
    model.to(device)

    # Load the dataset (for example, UniRef50) from the HF datasets.
    dataset = load_data(cfg.experiment.dataset, "train", cfg.paths.hf_cache_dir)
    print("Number of sequences in dataset:", len(dataset))

    embeddings = []
    causal_D_list = []
    chosen_token_indices = []

    # Define candidate token positions (skip [CLS] token at position 0)
    candidate_range = range(1, 10)
    num_samples = 100
    sample_dataset = dataset.select(range(num_samples))

    for sample in sample_dataset:
        seq = sample["sequence"]
        # Evaluate candidate tokens for this sequence
        candidate_results = evaluate_candidate_tokens(seq, tokenizer, model, candidate_range, device)
        best_token = max(candidate_results, key=candidate_results.get)
        best_D = candidate_results[best_token]
        causal_D_list.append(best_D)
        chosen_token_indices.append(best_token)
        
        # Extract the baseline embedding for downstream tasks.
        emb = get_baseline_embedding(seq, tokenizer, model, device)
        embeddings.append(emb)

    embeddings = np.stack(embeddings)  # Shape: (num_samples, emb_dim)
    print("Embeddings shape:", embeddings.shape)
    print("Causal differences (max D per sequence):", causal_D_list)
    print("Best candidate token indices per sequence:", chosen_token_indices)

    # Downstream classification: create dummy binary labels.
    np.random.seed(42)
    y = np.random.randint(0, 2, size=embeddings.shape[0])

    # Simulate causal feature selection: compute dummy causal scores per embedding dimension.
    embedding_dim = embeddings.shape[1]
    causal_scores = np.abs(np.random.randn(embedding_dim))
    threshold = np.percentile(causal_scores, 80)  # Select top 20%
    causal_feature_mask = causal_scores >= threshold
    print(f"Selected {np.sum(causal_feature_mask)} causal features out of {embedding_dim}.")

    # Evaluate downstream classifiers.
    # Correct indexing: use causal_feature_mask to slice the embeddings along the feature axis.
    acc_full = classifier(embeddings, y)
    acc_causal = classifier(embeddings[:, causal_feature_mask], y)

    print("Classifier Accuracy (full embeddings):", acc_full)
    print("Classifier Accuracy (causal features):", acc_causal)


if __name__ == "__main__":
    main()
