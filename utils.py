import os
import pandas as pd
from datasets import Dataset

from bert_score import score
from nltk.translate.bleu_score import corpus_bleu
from torch.utils.data import DataLoader


def load_parallel_dataset(
    data_dir: str, split: str = "train", size: int | None = None
) -> Dataset:
    """
    Loads parallel Sanskrit-English sentence pairs and aligns them by Source_id.
    Returns a standard datasets.Dataset object.
    """
    length = 1000 if split == "dev" or split == "test" else 10000
    size = (
        size
        if size is not None
        else 1000
        if split == "dev" or split == "test"
        else 10000
    )
    en_file = os.path.join(data_dir, f"{split}_en_{length}.csv")
    sa_file = os.path.join(data_dir, f"{split}_sa_{length}.csv")

    df_en = pd.read_csv(en_file, skipinitialspace=True, nrows=size)
    df_sa = pd.read_csv(sa_file, skipinitialspace=True, nrows=size)

    df_merged = pd.merge(df_sa, df_en, on="Source_id", how="inner")

    df_merged["Sentence_sa"] = (
        df_merged["Sentence_sa"].fillna("").astype(str).str.strip()
    )
    df_merged["Sentence_en"] = (
        df_merged["Sentence_en"].fillna("").astype(str).str.strip()
    )

    valid_indices = [
        i
        for i, (sa, en) in enumerate(
            zip(df_merged["Sentence_sa"], df_merged["Sentence_en"])
        )
        if sa and en
    ]

    filtered_dict = {
        "sa": [df_merged["Sentence_sa"].iloc[i] for i in valid_indices],
        "en": [df_merged["Sentence_en"].iloc[i] for i in valid_indices],
        "id": [df_merged["Source_id"].iloc[i] for i in valid_indices],
    }

    return Dataset.from_dict(filtered_dict)


def dataset_to_dataloader(
    dataset: Dataset, tokenizer, max_input_length: int = 128, batch_size: int = 128
):
    def collate_fn(batch):
        sa_texts = [d["sa"] for d in batch]
        en_texts = [d["en"] for d in batch]
        source_ids_batch = [d["id"] for d in batch]

        inputs = tokenizer(
            sa_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_input_length,
        )

        return {
            "inputs": inputs,
            "references": en_texts,
            "ids": source_ids_batch,
        }

    return DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn)


def load_embed_dataset(data_dir: str, split: str = "train", size: int = 0) -> Dataset:
    """
    Loads text dataset and formats it for embedding training.
    Returns a dataset ready for embedding-based training.
    """
    if split == "dev" or split == "test":
        size = 1000

    en_file = os.path.join(data_dir, f"{split}_en_{size}.csv")
    sa_file = os.path.join(data_dir, f"{split}_sa_{size}.csv")

    df_en = pd.read_csv(en_file, skipinitialspace=True)
    df_sa = pd.read_csv(sa_file, skipinitialspace=True)

    df_merged = pd.merge(df_sa, df_en, on="Source_id", how="inner")

    df_merged["sa"] = df_merged["Sentence_sa"].fillna("").astype(str).str.strip()
    df_merged["en"] = df_merged["Sentence_en"].fillna("").astype(str).str.strip()

    df_filtered = df_merged[(df_merged["sa"] != "") & (df_merged["en"] != "")]
    sa_list = df_filtered["sa"].tolist()
    en_list = df_filtered["en"].tolist()

    if split != "test":
        return Dataset.from_dict(
            {
                "sa": sa_list + en_list,
                "en": en_list + sa_list,
                "score": [1] * len(sa_list) * 2,
            }
        )
    else:
        return Dataset.from_dict(
            {"sa": sa_list, "en": en_list, "score": [1] * len(sa_list)}
        )


def count_parameters(model):
    """Count total and trainable parameters using Hugging Face's native method"""
    # model.num_parameters() handles shared/tied weights perfectly
    total_params = model.num_parameters(only_trainable=False)
    trainable_params = model.num_parameters(only_trainable=True)
    return total_params, trainable_params


def compute_metrics(predictions, references):
    """Compute BLEU and BERTScore metrics"""
    print("\n--- Computing Metrics ---")

    # BLEU Score
    refs_for_nltk = [[ref.split()] for ref in references]
    preds_for_nltk = [pred.split() for pred in predictions]
    bleu_score = corpus_bleu(refs_for_nltk, preds_for_nltk)

    # BERTScore
    print("Computing BERTScore...")
    _, _, F1 = score(predictions, references, lang="en", model_type="roberta-large")
    bert_f1 = F1.mean().item()  # F1 score

    return bleu_score, bert_f1
