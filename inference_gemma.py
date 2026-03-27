import time
import pandas as pd
import torch
import numpy as np
import wandb
import re
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from utils import load_parallel_dataset, compute_metrics, count_parameters

# --- NEW IMPORTS FOR DYNAMIC FEW-SHOT ---
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


class GemmaConfig:
    data_dir: str = "NLP_Dataset"
    model_name: str = "google/gemma-3-1b-it"
    max_input_length: int = 1024  # Increased to fit dynamic examples safely
    max_target_length: int = 256
    batch_size: int = 32
    num_few_shot: int = 2  # Number of dynamic examples to retrieve
    output_file: str = "gemma_submission.csv"


def load_gemma_model(model_name):
    """Load Gemma model for Sanskrit to English translation"""
    print(f"Loading Gemma model: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"  # Set left padding for batched generation
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float16, device_map="auto", attn_implementation="sdpa"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Model loaded on {device}")
    return tokenizer, model, device


def clean_translation(text):
    """Remove conversational filler the model might add"""
    text = re.sub(
        r"^(Here is the translation:?\s*|Translation:?\s*|English:?\s*|Sure[^:]*:?\s*)",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = text.replace("<end_of_turn>", "").replace("<eos>", "")
    text = text.strip(" \"'\n\t")
    return text


def generate_translations(
    model,
    tokenizer,
    device,
    test_texts,
    train_texts,
    train_refs,
    vectorizer,
    train_tfidf,
    batch_size=1,
    max_target_length=256,
    max_input_length=1024,
    num_few_shot=2,
):
    """Generate translations using Dynamic Few-Shot Retrieval"""
    model.eval()
    translations = []

    # 1. Define terminators to stop hallucinations
    terminators = [tokenizer.eos_token_id]
    if "<end_of_turn>" in tokenizer.vocab:
        terminators.append(tokenizer.vocab["<end_of_turn>"])

    with torch.no_grad():
        for i in tqdm(
            range(0, len(test_texts), batch_size), desc="Generating translations"
        ):
            batch_texts = test_texts[i : i + batch_size]

            # --- DYNAMIC RETRIEVAL STEP ---
            # Transform the current batch of test sentences into TF-IDF vectors
            batch_tfidf = vectorizer.transform(batch_texts)

            # Compute similarity against the ENTIRE training set instantly
            similarities = cosine_similarity(batch_tfidf, train_tfidf)

            messages_list = []
            for idx, text in enumerate(batch_texts):
                # Get indices of the top-K most similar training sentences
                top_k_indices = similarities[idx].argsort()[-num_few_shot:][::-1]

                # Start building the prompt
                messages = [
                    {
                        "role": "system",
                        "content": "You are a specialized Machine Translation system. You only output the final translated English string. NO explanations, NO formatting, NO lists, NO word-by-word breakdowns. Output the translation and immediately stop.",
                    },
                    # --- STATIC EXAMPLE (Anchors the style) ---
                    {
                        "role": "user",
                        "content": "Translate the following Sanskrit text to English: एक्लिप्स् इति प्रोग्रामर् कृते दोषान्वेषणे अपि साहाय्यं करोति।",
                    },
                    {
                        "role": "model",
                        "content": "Eclipse also helps the programmer to find out errors.",
                    },
                ]

                # Inject the dynamically retrieved examples
                for train_idx in top_k_indices:
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Translate the following Sanskrit text to English: {train_texts[train_idx]}",
                        }
                    )
                    messages.append(
                        {
                            "role": "model",
                            "content": train_refs[train_idx],
                        }
                    )

                # Finally, append the actual test sentence we want to translate
                messages.append(
                    {
                        "role": "user",
                        "content": f"Translate the following Sanskrit text to English: {text}",
                    }
                )

                messages_list.append(messages)

            # --- GENERATION STEP ---
            prompt_strings = [
                tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                for messages in messages_list
            ]

            batch_inputs = tokenizer(
                prompt_strings,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_input_length,  # Use larger input length so prompt fits
            ).to(model.device)

            generated_tokens = model.generate(
                **batch_inputs,
                max_new_tokens=max_target_length,
                num_beams=3,
                use_cache=True,
                do_sample=False,
                repetition_penalty=1.00,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=terminators,
            )

            # Decode only the generated part (not the prompt)
            batch_translations = []
            for j, generated_token in enumerate(generated_tokens):
                prompt_length = batch_inputs["input_ids"].shape[1]

                generated_text = tokenizer.decode(
                    generated_token[prompt_length:],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=True,
                ).strip()

                cleaned_text = clean_translation(generated_text)
                batch_translations.append(cleaned_text)

            translations.extend(batch_translations)

    return translations


def main():
    config = GemmaConfig()

    wandb.init(
        project="nlp-assignment-2",
        name="gemma-3-1b-it-dynamic-fewshot",
        config=config.__dict__,
    )

    # --- 1. LOAD TEST & TRAIN DATA ---
    print("Loading test and train data...")
    test_ds = load_parallel_dataset(config.data_dir, split="test")
    train_ds = load_parallel_dataset(
        config.data_dir, split="train"
    )  # Load training data!

    test_source_texts = [item["sa"] for item in test_ds]
    test_references = [item["en"] for item in test_ds]
    test_source_ids = [item.get("id", str(i)) for i, item in enumerate(test_ds)]

    train_source_texts = [item["sa"] for item in train_ds]
    train_references = [item["en"] for item in train_ds]

    print(
        f"Loaded {len(test_source_texts)} test samples and {len(train_source_texts)} train samples."
    )

    # --- 2. FIT TF-IDF VECTORIZER ---
    print("Fitting TF-IDF Vectorizer on training data...")
    # char_wb analyzer is excellent for Sanskrit because it catches word roots and sandhi splits
    vectorizer = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 2), max_features=50000
    )
    train_tfidf = vectorizer.fit_transform(train_source_texts)
    print("TF-IDF Matrix shape:", train_tfidf.shape)

    # --- 3. LOAD MODEL ---
    tokenizer, model, device = load_gemma_model(config.model_name)
    total_params, trainable_params = count_parameters(model)
    print(f"Model loaded with {total_params:,} total parameters")

    # --- 4. RUN INFERENCE ---
    print("\n--- Running Inference with Dynamic Few-Shot ---")
    start_time = time.time()

    predictions = generate_translations(
        model=model,
        tokenizer=tokenizer,
        device=device,
        test_texts=test_source_texts,
        train_texts=train_source_texts,
        train_refs=train_references,
        vectorizer=vectorizer,
        train_tfidf=train_tfidf,
        batch_size=config.batch_size,
        max_target_length=config.max_target_length,
        max_input_length=config.max_input_length,
        num_few_shot=config.num_few_shot,
    )
    del model
    torch.cuda.empty_cache()

    inference_time = time.time() - start_time
    print(f"Inference completed in {inference_time:.2f} seconds")

    print("\n--- Sample Translations ---")
    for i in range(min(5, len(predictions))):
        print(f"Source: {test_source_texts[i]}")
        print(f"Ref   : {test_references[i]}")
        print(f"Pred  : {predictions[i]}")
        print("-" * 50)

    bleu_score, bert_f1 = compute_metrics(predictions, test_references)

    print(f"\nTest BLEU: {bleu_score:.4f}")
    print(f"Test BERTScore F1: {bert_f1:.2f}")

    submission_df = pd.DataFrame(
        {"Source_id": test_source_ids, "Sentence_en": predictions}
    )
    submission_df.to_csv("submission.csv", index=False, encoding="utf-8")
    print(f"Submission file saved to submission.csv with {len(submission_df)} rows")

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
