"""
pretraining.py
Distributed pretraining script using FSDP on TinyStories with memmapped data.
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.distributed.fsdp import FullStateDictConfig, StateDictType, FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import ModuleWrapPolicy
import numpy as np
import wandb

# Custom Triton RMSNorm implementation
from custom_kernels import CustomRMSNorm


def setup_distributed():
    """Initialize distributed training environment."""
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank


def cleanup_distributed():
    """Shutdown distributed process group."""
    dist.destroy_process_group()


class SLMTransformerBlock(nn.Module):
    """Single transformer block with RMSNorm, attention, and feedforward."""

    def __init__(self, dim: int, heads: int):
        super().__init__()

        self.norm1 = CustomRMSNorm(dim)

        # Standard multi-head self-attention
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=heads, batch_first=True)

        self.norm2 = CustomRMSNorm(dim)

        # Feedforward network
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Self-attention with residual connection
        attn_out, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x))
        x = x + attn_out

        # Feedforward with residual connection
        x = x + self.ffn(self.norm2(x))
        return x


class TinyToolLM(nn.Module):
    """Small transformer language model used for pretraining."""

    def __init__(self, vocab_size=50304, dim=1024, depth=8, heads=8):
        super().__init__()

        # Token embedding layer
        self.embedding = nn.Embedding(vocab_size, dim)

        # Transformer stack
        self.layers = nn.ModuleList([SLMTransformerBlock(dim, heads) for _ in range(depth)])

        # Final normalization before logits
        self.norm_final = CustomRMSNorm(dim)

        # Output projection to vocabulary
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embedding(x)

        # Pass through transformer layers
        for layer in self.layers:
            x = layer(x)

        x = self.norm_final(x)

        # Return token logits
        return self.lm_head(x)


def get_batch(data: np.memmap, batch_size: int, seq_len: int, device: int):
    """Sample a random batch of token sequences from memmapped data."""

    # Random starting positions
    ix = torch.randint(len(data) - seq_len - 1, (batch_size,))

    # Input tokens
    x = torch.stack([
        torch.from_numpy((data[i: i + seq_len]).astype(np.int64)) for i in ix
    ])

    # Next-token prediction targets
    y = torch.stack([
        torch.from_numpy((data[i + 1: i + 1 + seq_len]).astype(np.int64)) for i in ix
    ])

    return x.cuda(device), y.cuda(device)


def main():
    # Initialize distributed environment
    local_rank = setup_distributed()
    world_size = int(os.environ["WORLD_SIZE"])

    # Only log from rank 0
    if local_rank == 0:
        wandb.init(project="Project-TinyToolLM", name=f"Pretraining-FSDP-{world_size}GPUs")

    model = TinyToolLM()

    # Automatically wrap transformer blocks with FSDP
    auto_wrap_policy = ModuleWrapPolicy({SLMTransformerBlock})

    model = FSDP(
        model,
        auto_wrap_policy=auto_wrap_policy,
        device_id=torch.cuda.current_device(),
        mixed_precision=torch.distributed.fsdp.MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            buffer_dtype=torch.bfloat16,
        )
    )

    # Optimizer used for pretraining
    optimizer = optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.1)

    # Standard language modeling loss
    criterion = nn.CrossEntropyLoss()

    batch_size, seq_len = 16, 1024

    # Path to binary token dataset
    data_path = "/data/training_dataset.bin"

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Binary data not found at {data_path}")

    # Memory-map token file for efficient random access
    data = np.memmap(data_path, dtype=np.uint16, mode='r')

    if local_rank == 0:
        print(f"Model wrapped in FSDP.")
        print(f"Loaded Pretraining dataset with {len(data):,} tokens.")
        print(f"Starting Pretraining...")

    model.train()

    # Training loop (~2 epochs)
    for step in range(14466):

        t0 = time.time()

        # Sample batch from dataset
        inputs, targets = get_batch(data, batch_size, seq_len, local_rank)

        optimizer.zero_grad()

        outputs = model(inputs)

        # Compute next-token prediction loss over all tokens
        loss = criterion(outputs.view(-1, outputs.size(-1)), targets.view(-1))

        loss.backward()
        optimizer.step()

        torch.cuda.synchronize()
        dt = time.time() - t0

        tokens_per_sec = (batch_size * seq_len * world_size) / dt

        # Log training metrics
        if local_rank == 0 and step % 10 == 0:
            print(f"Step {step:04d} | Loss: {loss.item():.4f} | {tokens_per_sec:,.0f} tokens/sec")
            wandb.log({"pretrain_loss": loss.item(), "tokens_per_sec": tokens_per_sec})

    # Save full model weights from rank 0
    save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)

    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_policy):
        cpu_state_dict = model.state_dict()

    if local_rank == 0:
        save_path = "/model/pretrained_model.pt"
        torch.save(cpu_state_dict, save_path)

        print(f"Model weights successfully saved to {save_path}")
        wandb.finish()

    cleanup_distributed()


if __name__ == "__main__":
    main()