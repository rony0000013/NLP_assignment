import time
import pandas as pd
import torch
import numpy as np
import wandb
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from utils import load_parallel_dataset, compute_metrics, count_parameters

np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


class NLLBConfig:
    data_dir: str = "NLP_Dataset"
    model_name: str = "facebook/nllb-200-distilled-600M"
    max_input_length: int = 256
    max_target_length: int = 256
    batch_size: int = 32  # NLLB is smaller than Gemma, we can use a larger batch size
    output_file: str = "nllb_submission.csv"


def load_nllb_model(model_name):
    """Load NLLB model for Sanskrit (san_Deva) to English (eng_Latn) translation"""
    print(f"Loading NLLB model: {model_name}")

    # Load tokenizer with Sanskrit as the source language
    tokenizer = AutoTokenizer.from_pretrained(model_name, src_lang="san_Deva")

    # Load the Encoder-Decoder model
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name, dtype=torch.float16, device_map="auto"
    )
    model.tie_weights()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Model loaded on {device}")

    return tokenizer, model, device


def generate_translations(
    model, tokenizer, device, texts, batch_size=16, max_length=256
):
    """Generate translations using NLLB"""
    model.eval()
    translations = []

    # We must explicitly tell NLLB to generate English tokens.
    # We use convert_tokens_to_ids to avoid AttributeError on fast tokenizers.
    eng_lang_id = tokenizer.convert_tokens_to_ids("eng_Latn")

    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="Generating translations"):
            batch_texts = texts[i : i + batch_size]

            # Tokenize the input Sanskrit text natively
            inputs = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(device)

            # Generate English translation using Beam Search for high BLEU
            generated_tokens = model.generate(
                **inputs,
                forced_bos_token_id=eng_lang_id,  # Force English output
                max_length=max_length,  # Fixed: silences the warning
                num_beams=4,  # Beam search produces better NMT translations
            )

            # Decode the tokens back to text (No prompt slicing required for Encoder-Decoder)
            batch_translations = tokenizer.batch_decode(
                generated_tokens, skip_special_tokens=True
            )

            translations.extend(batch_translations)

    return translations


def main():
    config = NLLBConfig()

    # Initialize wandb
    wandb.init(
        project="nlp-assignment-2",
        name="nllb-200-distilled-600M-inference",
        config=config.__dict__,
    )

    print("Loading test data...")
    test_ds = load_parallel_dataset(config.data_dir, split="test")

    # Extract source texts and references
    source_texts = [item["sa"] for item in test_ds]
    references = [item["en"] for item in test_ds]
    source_ids = [item.get("id", str(i)) for i, item in enumerate(test_ds)]

    print(f"Loaded {len(source_texts)} test samples")

    # Load model
    tokenizer, model, device = load_nllb_model(config.model_name)

    # Count model parameters
    total_params, trainable_params = count_parameters(model)
    print(f"Model loaded with {total_params:,} total parameters")
    print(f"Trainable parameters: {trainable_params:,}")

    # Generate translations
    print("\n--- Running Inference ---")
    start_time = time.time()

    predictions = generate_translations(
        model,
        tokenizer,
        device,
        source_texts,
        config.batch_size,
        max_length=config.max_target_length,
    )
    del model
    torch.cuda.empty_cache()

    inference_time = time.time() - start_time
    print(f"Inference completed in {inference_time:.2f} seconds")

    # Display sample translations
    print("\n--- Sample Translations ---")
    for i in range(min(5, len(predictions))):
        print(f"Source: {source_texts[i]}")
        print(f"Ref   : {references[i]}")
        print(f"Pred  : {predictions[i]}")
        print("-" * 50)

    # Compute metrics
    bleu_score, bert_f1 = compute_metrics(predictions, references)

    print(f"\nTest BLEU: {bleu_score:.4f}")
    print(f"Test BERTScore F1: {bert_f1:.2f}")

    # Generate proper submission.csv as required by assignment
    submission_df = pd.DataFrame({"Source_id": source_ids, "Sentence_en": predictions})
    submission_df.to_csv(config.output_file, index=False, encoding="utf-8")
    print(
        f"Submission file saved to {config.output_file} with {len(submission_df)} rows"
    )

    # Log to wandb
    wandb.log(
        {
            "test_bleu": bleu_score,
            "test_bertscore_f1": bert_f1,
            "inference_time": inference_time,
            "num_samples": len(predictions),
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
        }
    )

    wandb.finish()
    print("Inference completed successfully!")


if __name__ == "__main__":
    main()
