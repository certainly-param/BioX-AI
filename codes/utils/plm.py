import torch
from transformers import AutoTokenizer, AutoModel

plm_map = {
    "esm2": "facebook/esm2_t6_8M_UR50D",
    "esm1b": "facebook/esm1b_t33_650M_UR50S",
    "protbert": "Rostlab/prot_bert",
    "prott5": "Rostlab/prot_t5_xl_uniref50",
    "tape": "Rostlab/tape-base",
    "unirep": "Rostlab/unirep"
}

def load_plm(name, cache_dir):
    model_name = plm_map[name]
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
    model = AutoModel.from_pretrained(model_name, cache_dir=cache_dir)
    model.eval()

    return model, tokenizer

def get_protein_embedding(sequence, tokenizer, model, model_name="esm2"):
    inputs = tokenizer(sequence, return_tensors="pt")
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Handle different model architectures
    if "esm" in model_name or "protbert" in model_name:
        # For ESM and ProtBERT, use [CLS] token
        embedding = outputs.last_hidden_state[:, 0, :].squeeze()
    elif "prott5" in model_name:
        # For ProtT5, use the encoder's last hidden state
        embedding = outputs.last_hidden_state.mean(dim=1).squeeze()
    elif "tape" in model_name:
        # For TAPE, use the pooled output
        embedding = outputs.pooler_output.squeeze()
    elif "unirep" in model_name:
        # For UniRep, use the last hidden state
        embedding = outputs.last_hidden_state.mean(dim=1).squeeze()
    else:
        # Default to [CLS] token
        embedding = outputs.last_hidden_state[:, 0, :].squeeze()
    
    return embedding
