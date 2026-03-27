import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sentence_transformers import (
    losses,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
    SentenceTransformer,
)
import torch
from typing import List
from sentence_transformers.evaluation import SentenceEvaluator
import wandb

from utils import load_embed_dataset

np.random.seed(42)
torch.manual_seed(42)


class CosineSimilarityEvaluator(SentenceEvaluator):
    """Custom evaluator that computes avg cosine similarity on the TRUNCATED Matryoshka dimensions."""

    def __init__(
        self,
        sentences1,
        sentences2,
        target_dim,
        name="cosine_similarity",
        batch_size=32,
    ):
        self.sentences1 = sentences1
        self.sentences2 = sentences2
        self.target_dim = target_dim
        self.name = name
        self.batch_size = batch_size

    def __call__(self, model, output_path=None, epoch=-1, steps=-1):
        embeddings1 = model.encode(
            self.sentences1, batch_size=self.batch_size, convert_to_tensor=True
        )
        embeddings2 = model.encode(
            self.sentences2, batch_size=self.batch_size, convert_to_tensor=True
        )

        # Slice embeddings to the target Matryoshka dimension
        embeddings1 = embeddings1[:, : self.target_dim]
        embeddings2 = embeddings2[:, : self.target_dim]

        # Compute cosine similarities
        cos_similarities = torch.nn.functional.cosine_similarity(
            embeddings1, embeddings2
        )
        avg_cosine_sim = cos_similarities.mean().item()

        return {f"{self.name}": avg_cosine_sim}


class Config:
    data_dir: str = "NLP_Dataset"

    # Easily swap this to test different base architectures
    model_name: str = "intfloat/multilingual-e5-small"

    do_train: bool = False
    epochs: int = 15
    warmup_steps: int = 100
    learning_rate: float = (
        3e-5  # Safe learning rate for fine-tuning pre-trained weights
    )
    batch_size: int = 64
    target_dim: int = 16  # Your desired final submission dimension
    output_path: str = f"models/{model_name.split('/')[-1]}"
    name: str = model_name.split("/")[-1]

    def to_dict(self) -> dict:
        return {
            "data_dir": self.data_dir,
            "model_name": self.model_name,
            "do_train": self.do_train,
            "epochs": self.epochs,
            "warmup_steps": self.warmup_steps,
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "target_dim": self.target_dim,
            "output_path": self.output_path,
        }


def plot_tsne(
    sa_emb: np.ndarray,
    en_emb: np.ndarray,
    output_path: str = "tsne_plot.png",
    num_samples: int = 100,
):
    # Sample corresponding pairs together to preserve relationships
    total_pairs = min(len(sa_emb), len(en_emb))
    sample_indices = np.random.choice(total_pairs, num_samples, replace=False)
    
    sa_subset = sa_emb[sample_indices]
    en_subset = en_emb[sample_indices]

    combined = np.vstack((sa_subset, en_subset))
    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    embeddings_2d = tsne.fit_transform(combined)

    sa_2d = embeddings_2d[:num_samples]
    en_2d = embeddings_2d[num_samples:]

    plt.figure(figsize=(12, 8))
    plt.scatter(sa_2d[:, 0], sa_2d[:, 1], c="blue", label="Sanskrit", alpha=0.6)
    plt.scatter(en_2d[:, 0], en_2d[:, 1], c="red", label="English", alpha=0.6)

    for i in range(num_samples):
        plt.plot(
            [sa_2d[i, 0], en_2d[i, 0]], [sa_2d[i, 1], en_2d[i, 1]], "k-", alpha=0.1
        )

    plt.title("t-SNE Visualization of Sanskrit-English Sentence Embeddings")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")

    wandb.log_artifact(output_path, name="tsne_plot")
    print(f"Saved t-SNE plot to {output_path}")


class SentenceEmbeddingModel:
    def __init__(self, model_name: str, target_dim: int, device: str = None):
        self.device = (
            ("cuda" if torch.cuda.is_available() else "cpu")
            if device is None
            else device
        )
        self.model_name = model_name
        self.name = model_name.split("/")[-1]
        self.target_dim = target_dim

        # For Matryoshka, we DO NOT add a dense layer. We load the raw model.
        if os.path.isdir(f"models/{self.name}/latest"):
            print(
                f"Loading local model from models/{self.name}/latest on {self.device}..."
            )
            self.model = SentenceTransformer(
                f"models/{self.name}/latest", device=self.device
            )
        else:
            print(f"Loading {model_name} on {self.device}...")
            self.model = SentenceTransformer(model_name, device=self.device)

    def encode(self, sentences: List[str], batch_size: int = 32) -> np.ndarray:
        return self.model.encode(
            sentences,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
        )

    def get_native_dimension(self) -> int:
        return self.model.get_sentence_embedding_dimension()


def main():
    config = Config()

    wandb.init(
        project="nlp-assignment-1",
        name=f"{config.name}_{config.target_dim}dim_matryoshka",
        config=config.to_dict(),
    )

    os.makedirs(config.output_path, exist_ok=True)
    best_model_path = os.path.join(config.output_path, "latest")

    print("\n--- Initializing Model ---")
    model = SentenceEmbeddingModel(
        model_name=config.model_name, target_dim=config.target_dim
    )

    native_dim = model.get_native_dimension()
    print(f"Native Model Dimension: {native_dim}")
    print(f"Target Truncated Dimension: {config.target_dim}")

    if config.do_train:
        print("\n--- Training Model ---")
        train_data = load_embed_dataset(config.data_dir, split="train", size=10000)
        eval_data = load_embed_dataset(config.data_dir, split="test", size=1000)

        # Notice we pass target_dim so it evaluates the sliced vector, not the 384 vector
        evaluator = CosineSimilarityEvaluator(
            sentences1=eval_data["sa"],
            sentences2=eval_data["en"],
            target_dim=config.target_dim,
            name="cosine_similarity",
            batch_size=config.batch_size,
        )

        # 1. Setup Base Symmetric Loss
        base_loss = losses.MultipleNegativesRankingLoss(model=model.model, scale=30.0)

        # 2. Configure Matryoshka Dimensions dynamically
        m_dims = [native_dim, 256, 128, 64, 32, 16]
        # Ensure our target dim is in the list, sort descending, and remove duplicates
        m_dims.append(config.target_dim)
        m_dims = sorted(list(set([d for d in m_dims if d <= native_dim])), reverse=True)
        print(f"Training across Matryoshka Dimensions: {m_dims}")

        # 3. Wrap in Matryoshka Loss
        train_loss = losses.MatryoshkaLoss(
            model=model.model,
            loss=base_loss,
            matryoshka_dims=m_dims,
            matryoshka_weights=[1] * len(m_dims),
        )

        args = SentenceTransformerTrainingArguments(
            output_dir=config.output_path,
            per_device_train_batch_size=config.batch_size,
            per_device_eval_batch_size=config.batch_size,
            num_train_epochs=config.epochs,
            warmup_steps=config.warmup_steps,
            learning_rate=config.learning_rate,
            save_strategy="best",
            eval_strategy="epoch",
            load_best_model_at_end=True,
            save_total_limit=2,
            report_to="wandb",
            bf16=True,
        )

        trainer = SentenceTransformerTrainer(
            model=model.model,
            args=args,
            train_dataset=train_data,
            eval_dataset=eval_data,
            evaluator=evaluator,
            loss=train_loss,
        )

        trainer.train()

        trainer.model.save_pretrained(best_model_path)
        print(f"Best model saved to {best_model_path}")

    else:
        model = SentenceEmbeddingModel(
            model_name=config.model_name, target_dim=config.target_dim
        )

    print("\n--- Evaluating Model on Test Set ---")
    test_data = load_embed_dataset(config.data_dir, split="test")

    # Generate full-sized embeddings
    sa_embeddings_full = model.encode(test_data["sa"], batch_size=config.batch_size)
    en_embeddings_full = model.encode(test_data["en"], batch_size=config.batch_size)

    # TRUNCATE to target dimension for scoring and saving
    sa_embeddings = sa_embeddings_full[:, : config.target_dim]
    en_embeddings = en_embeddings_full[:, : config.target_dim]

    cos_sim = (
        torch.nn.functional.cosine_similarity(
            torch.tensor(sa_embeddings), torch.tensor(en_embeddings)
        )
        .mean()
        .item()
    )

    print("\nModel Stats:")
    print(f"Final Dimension (Lower is better): {config.target_dim}")
    print(f"Cosine Similarity (Higher is better): {cos_sim:.4f}")
    
    # Show 5 examples of pairwise cosine similarities
    print("\n--- Example Pairwise Cosine Similarities ---")
    example_indices = np.random.choice(len(sa_embeddings), 5, replace=False)
    for i, idx in enumerate(example_indices, 1):
        sa_vec = torch.tensor(sa_embeddings[idx]).unsqueeze(0)
        en_vec = torch.tensor(en_embeddings[idx]).unsqueeze(0)
        pair_sim = torch.nn.functional.cosine_similarity(sa_vec, en_vec).item()
        print(f"Example {i}: {pair_sim:.4f}")
        print(f"  Sanskrit: {test_data['sa'][idx]}")
        print(f"  English:  {test_data['en'][idx]}")
        print()

    wandb.log(
        {"test_cosine_similarity": cos_sim, "embedding_dimension": config.target_dim}
    )

    np.save("sa_embeddings.npy", sa_embeddings)
    np.save("en_embeddings.npy", en_embeddings)

    plot_tsne(
        sa_embeddings,
        en_embeddings,
        output_path="tsne_100_samples.png",
        num_samples=min(100, len(test_data)),
    )

    wandb.finish()


if __name__ == "__main__":
    main()
