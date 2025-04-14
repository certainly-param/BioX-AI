import torch
from transformers import AutoTokenizer, AutoModel


plm_map = {
    "esm2": "facebook/esm2_t6_8M_UR50D"
}
# TODO: Add other PLMs


def load_plm(name, cache_dir):
    model_name = plm_map[name]
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
    model = AutoModel.from_pretrained(model_name, cache_dir=cache_dir)
    model.eval()

    return model, tokenizer


def get_protein_embedding(sequence, tokenizer, model):
    # Tokenize the protein sequence (depends on the model's expected tokenization)
    inputs = tokenizer(sequence, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)

    # Typically, you can take the [CLS] token representation or average the token embeddings:
    embedding = outputs.last_hidden_state[:, 0, :].squeeze()

    return embedding
