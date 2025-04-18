import torch
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Add parent directory to path
from utils.plm import load_plm, get_protein_embedding

def main():
    # Example protein sequence (this is a fragment of the human hemoglobin alpha chain)
    protein_sequence = "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR"
    
    # Loading ProtBERT model and tokenizer
    cache_dir = os.path.expanduser("~/.cache/huggingface/")
    print(f"Using cache directory: {cache_dir}")
    model, tokenizer = load_plm("protbert", cache_dir)
    
    # Get protein embedding
    embedding = get_protein_embedding(protein_sequence, tokenizer, model, model_name="protbert")

    print(f"Protein sequence length: {len(protein_sequence)}")
    print(f"Embedding shape: {embedding.shape}")
    print(f"Embedding device: {embedding.device}")
    print(f"Embedding dtype: {embedding.dtype}")
    
    # Example of using the embedding for downstream tasks
    print("\nFirst 10 values of the embedding:")
    print(embedding[:10].cpu().numpy()) # Just showing the first 10 values of the embedding

if __name__ == "__main__":
    main() 