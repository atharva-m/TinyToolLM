"""
prepare_pretraining_dataset.py
Downloads TinyStories, tokenizes it, and streams tokens to a flat binary file.
"""

import os

# Enable Rust-accelerated downloads from HuggingFace Hub
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer
import multiprocessing as mp
from tqdm import tqdm

TOKENIZER_NAME = "gpt2"
DATASET_NAME = "roneneldan/TinyStories"
SAVE_DIR = "/data"


def process_chunk(batch):
    """Tokenize a batch of stories and append the EOT token."""
    
    # Load tokenizer inside worker process
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

    # Tokenize without truncation or padding
    input_ids = tokenizer(batch['text'], truncation=False, padding=False)['input_ids']

    # Append GPT-2 end-of-text token (50256) to each document
    tokens = [doc + [50256] for doc in input_ids]

    return {'tokens': tokens}


def main():
    # Ensure output directory exists
    os.makedirs(SAVE_DIR, exist_ok=True)

    print(f"Loading {DATASET_NAME}...")

    # Load TinyStories training split
    dataset = load_dataset(DATASET_NAME, split="train")

    print("Tokenizing TinyStories across multiple CPU cores...")

    # Tokenize dataset in parallel
    tokenized_dataset = dataset.map(
        process_chunk,
        batched=True,
        batch_size=2000,
        num_proc=mp.cpu_count(),
        remove_columns=dataset.column_names,
        desc="Tokenizing"
    )

    # Output binary file path
    bin_path = os.path.join(SAVE_DIR, "training_dataset.bin")

    print(f"Streaming tokens to {bin_path} in chunks to protect RAM...")

    with open(bin_path, "wb") as f:

        # Process dataset in document chunks to limit memory usage
        chunk_size = 50000

        for i in tqdm(range(0, len(tokenized_dataset), chunk_size), desc="Writing binary"):

            # Load a slice of tokenized documents
            batch = tokenized_dataset[i: i + chunk_size]['tokens']

            # Flatten list-of-lists into a single token sequence
            flat_batch = [token for sublist in batch for token in sublist]

            # Convert to uint16 for compact binary storage
            np_array = np.array(flat_batch, dtype=np.uint16)

            # Write raw bytes to file
            f.write(np_array.tobytes())

    # Report final file size
    file_size_gb = os.path.getsize(bin_path) / (1024 ** 3)

    print(f"Saved {file_size_gb:.2f} GB of binary tokens to {bin_path}")


if __name__ == "__main__":
    main()