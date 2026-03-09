"""
finetuning.py
Distributed supervised fine-tuning script using FSDP.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.distributed.fsdp import FullStateDictConfig, StateDictType, FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import ModuleWrapPolicy
import wandb
from custom_kernels import CustomRMSNorm


def setup_distributed():
    """Initialize distributed environment."""
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank


def cleanup_distributed():
    """Shutdown distributed process group."""
    dist.destroy_process_group()


class SLMTransformerBlock(nn.Module):
    """Transformer block with RMSNorm, attention, and feedforward."""

    def __init__(self, dim: int, heads: int, max_seq_len: int = 256):
        super().__init__()

        self.norm1 = CustomRMSNorm(dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=heads, batch_first=True)
        self.norm2 = CustomRMSNorm(dim)

        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )

        # Precompute causal mask once to avoid recomputing every forward pass
        causal_mask = torch.triu(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", causal_mask)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor = None) -> torch.Tensor:
        # Slice mask to match current sequence length
        seq_len = x.size(1)
        c_mask = self.causal_mask[:seq_len, :seq_len]

        # Self-attention with causal and padding masks
        attn_out, _ = self.attn(
            self.norm1(x),
            self.norm1(x),
            self.norm1(x),
            attn_mask=c_mask,
            key_padding_mask=pad_mask
        )

        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class TinyToolLM(nn.Module):
    """Transformer model used for smart-home tool SFT."""

    def __init__(self, vocab_size=50304, dim=1024, depth=8, heads=8, pad_token_id=50256):
        super().__init__()

        self.pad_token_id = pad_token_id

        self.embedding = nn.Embedding(vocab_size, dim)

        self.layers = nn.ModuleList(
            [SLMTransformerBlock(dim, heads) for _ in range(depth)]
        )

        self.norm_final = CustomRMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Mask padded tokens for attention
        pad_mask = (x == self.pad_token_id)

        x = self.embedding(x)

        for layer in self.layers:
            x = layer(x, pad_mask=pad_mask)

        x = self.norm_final(x)

        return self.lm_head(x)


class SFTDataset(Dataset):
    """Dataset wrapper for SFT input/label tensors."""

    def __init__(self, input_ids, labels):
        self.input_ids = input_ids
        self.labels = labels

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.labels[idx]


def main():
    # Initialize distributed training
    local_rank = setup_distributed()
    world_size = int(os.environ["WORLD_SIZE"])

    save_path = "/model/finetuned_model.pt"

    if local_rank == 0:
        wandb.init(project="Project-TinyToolLM", name=f"Finetuning-FSDP-{world_size}GPUs")

    model = TinyToolLM()

    # Load pretrained weights
    try:
        state_dict = torch.load(
            "/model/pretrained_model.pt",
            map_location="cpu",
            weights_only=True
        )

        # Remove FSDP wrapping prefixes
        clean_state_dict = {
            k.replace("_fsdp_wrapped_module.", ""): v
            for k, v in state_dict.items()
        }

        model.load_state_dict(clean_state_dict, strict=False)

    except FileNotFoundError:
        raise FileNotFoundError("Could not find pretrained weights!")

    # Wrap model with FSDP
    model = FSDP(
        model,
        auto_wrap_policy=ModuleWrapPolicy({SLMTransformerBlock}),
        device_id=torch.cuda.current_device(),
        mixed_precision=torch.distributed.fsdp.MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            buffer_dtype=torch.bfloat16
        )
    )

    optimizer = optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.1)

    # Ignore masked labels during training
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    # Load SFT dataset
    sft_data = torch.load("/data/sft_training_dataset.pt", weights_only=True)
    dataset = SFTDataset(sft_data["input_ids"], sft_data["labels"])

    # Train/validation split
    val_size = int(0.05 * len(dataset))
    train_size = len(dataset) - val_size

    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset,
        [train_size, val_size]
    )

    # Distributed samplers
    train_sampler = DistributedSampler(
        train_dataset,
        num_replicas=world_size,
        rank=local_rank,
        shuffle=True
    )

    val_sampler = DistributedSampler(
        val_dataset,
        num_replicas=world_size,
        rank=local_rank,
        shuffle=False
    )

    train_loader = DataLoader(train_dataset, batch_size=32, sampler=train_sampler)
    val_loader = DataLoader(val_dataset, batch_size=32, sampler=val_sampler)

    epochs = 5

    for epoch in range(epochs):

        train_sampler.set_epoch(epoch)

        model.train()

        for step, (inputs, targets) in enumerate(train_loader):

            inputs = inputs.cuda(local_rank)
            targets = targets.cuda(local_rank)

            optimizer.zero_grad()

            outputs = model(inputs)

            # Shift for next-token prediction
            shift_logits = outputs[..., :-1, :].contiguous()
            shift_labels = targets[..., 1:].contiguous()

            loss = criterion(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )

            loss.backward()

            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            if local_rank == 0 and step % 20 == 0:
                print(f"Epoch {epoch} | Step {step:03d} | Train Loss: {loss.item():.4f}")
                wandb.log({"train_loss": loss.item()})

        # Distributed validation loop
        model.eval()

        val_loss = 0.0

        with torch.no_grad():

            for inputs, targets in val_loader:

                inputs = inputs.cuda(local_rank)
                targets = targets.cuda(local_rank)

                outputs = model(inputs)

                shift_logits = outputs[..., :-1, :].contiguous()
                shift_labels = targets[..., 1:].contiguous()

                loss = criterion(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1)
                )

                val_loss += loss.item()

        # Synchronize validation loss across GPUs
        val_loss_tensor = torch.tensor(val_loss, device=local_rank)

        dist.all_reduce(val_loss_tensor, op=dist.ReduceOp.SUM)

        avg_val_loss = val_loss_tensor.item() / (len(val_loader) * world_size)

        if local_rank == 0:
            print(f"--- Epoch {epoch} Complete | Global Val Loss: {avg_val_loss:.4f} ---")
            wandb.log({"val_loss": avg_val_loss})

    # Save full model state dict
    save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)

    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_policy):
        cpu_state_dict = model.state_dict()

    if local_rank == 0:
        torch.save(cpu_state_dict, save_path)
        print(f"Fine-tuned model weights successfully saved to {save_path}")
        wandb.finish()

    cleanup_distributed()


if __name__ == "__main__":
    main()