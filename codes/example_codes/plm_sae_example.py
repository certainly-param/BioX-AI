import torch
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Add parent directory to path
from utils.plm import load_plm, get_protein_embedding
from utils.sae import GlobalBatchTopKMatryoshkaSAE

# The first run will take longer as it downloads the model. 
# Subsequent runs will be faster as they'll use the cached model.

def main():
    # Example protein sequence
    protein_sequence = "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR"
    
    # Setting cache directory to standard Hugging Face cache location
    cache_dir = os.path.expanduser("~/.cache/huggingface/")
    print(f"Using cache directory: {cache_dir}")
    
    # Loading ProtBERT model and tokenizer
    model, tokenizer = load_plm("protbert", cache_dir)
    
    # Getting protein embedding
    embedding = get_protein_embedding(protein_sequence, tokenizer, model, model_name="protbert")
    
    print(f"PLM Embedding shape: {embedding.shape}")
    
    # Configuring SAE
    cfg = {
        "seed": 42,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "dtype": torch.float32,
        "act_size": embedding.shape[-1], 
        "dict_size": 1024, 
        "group_sizes": [256, 256, 256, 256], 
        "top_k": 32,  
        "l1_coeff": 0.1,
        "n_batches_to_dead": 100, 
        "input_unit_norm": True, 
        "aux_penalty": 0.1,  
        "top_k_aux": 16 
    }
    
    # Initializing SAE
    sae = GlobalBatchTopKMatryoshkaSAE(cfg)
    
    # Preparing input for SAE 
    x = embedding.unsqueeze(0)     
    output = sae(x)
    
    print("\nSAE Output Information:")
    print(f"Reconstructed embedding shape: {output['sae_out'].shape}")
    print(f"Number of active features: {output['l0_norm'].item():.2f}")
    print(f"L1 norm: {output['l1_norm'].item():.2f}")
    print(f"Reconstruction loss: {output['l2_loss'].item():.2f}")
    print(f"Number of dead features: {output['num_dead_features'].item()}")
    
    # Example of using the sparse features for interpretation
    feature_acts = output['feature_acts'] 
    print("\nTop 5 most active features and their activation values:")
    top_5_features = torch.topk(feature_acts[0], 5)
    for i, (value, idx) in enumerate(zip(top_5_features.values, top_5_features.indices)):
        print(f"Feature {idx.item()}: {value.item():.4f}")

if __name__ == "__main__":
    main() 