from datasets import load_dataset


dataset_map = {
    "uniref50": "agemagician/uniref50"
}
# TODO: add other datasets


def load_data(name, split, cache_dir):
    dataset_name = dataset_map[name]
    dataset = load_dataset(
        dataset_name, 
        split=split, 
        cache_dir=cache_dir
    )

    return dataset
