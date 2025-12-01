import math
import os
import uuid

RUN_ID = str(uuid.uuid4())[:5]

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from data import TinyStoriesLoader


class TropicalPolytopeLayer(nn.Module):
    def __init__(self, input_dim, num_hyperplanes, output_dim):
        super().__init__()

        scale = 0.1

        self.P_slopes = nn.Parameter(
            torch.randn(output_dim, num_hyperplanes, input_dim) * scale
        )
        self.P_intercepts = nn.Parameter(
            torch.randn(output_dim, num_hyperplanes) * scale
        )

        self.Q_slopes = nn.Parameter(
            torch.randn(output_dim, num_hyperplanes, input_dim) * scale
        )
        self.Q_intercepts = nn.Parameter(
            torch.randn(output_dim, num_hyperplanes) * scale
        )

    def forward(self, x, temperature=1.0):
        p_planes = (
            torch.einsum("...i, o h i -> ...o h", x, self.P_slopes) + self.P_intercepts
        )

        q_planes = (
            torch.einsum("...i, o h i -> ...o h", x, self.Q_slopes) + self.Q_intercepts
        )

        if temperature < 1e-4:
            p_val, _ = torch.max(p_planes, dim=-1)
            q_val, _ = torch.max(q_planes, dim=-1)
        else:
            p_val = temperature * torch.logsumexp(p_planes / temperature, dim=-1)
            q_val = temperature * torch.logsumexp(q_planes / temperature, dim=-1)

        return p_val - q_val


class MultiHeadTropicalBlock(nn.Module):
    def __init__(self, d_model, num_faces, num_heads=8, expansion_factor=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.expanded_dim = d_model * expansion_factor

        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.expand_polytope = TropicalPolytopeLayer(
            input_dim=self.head_dim,
            num_hyperplanes=num_faces,
            output_dim=self.expanded_dim // num_heads,
        )

        self.contract_polytope = TropicalPolytopeLayer(
            input_dim=self.expanded_dim // num_heads,
            num_hyperplanes=num_faces,
            output_dim=self.head_dim,
        )

        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, temperature=1.0):
        residual = x
        B, T, C = x.size()

        x_heads = x.view(B, T, self.num_heads, self.head_dim)

        hidden_heads = self.expand_polytope(x_heads, temperature)

        out_heads = self.contract_polytope(hidden_heads, temperature)

        out = out_heads.view(B, T, C)

        return self.norm(residual + out)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_head, max_len):
        super().__init__()
        assert d_model % n_head == 0

        self.c_attn = nn.Linear(d_model, 3 * d_model)
        self.c_proj = nn.Linear(d_model, d_model)
        self.n_head = n_head
        self.d_head = d_model // n_head
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(max_len, max_len)).view(1, 1, max_len, max_len),
        )

    def forward(self, x):
        B, T, C = x.size()
        qkv = self.c_attn(x)
        q, k, v = qkv.split(C, dim=2)
        k = k.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
        att = torch.softmax(att, dim=-1)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class GeometricTransformerBlock(nn.Module):
    def __init__(self, d_model, n_head, num_faces, max_len):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head, max_len)
        self.ln2 = nn.LayerNorm(d_model)

        self.tropical_ffn = MultiHeadTropicalBlock(
            d_model=d_model, num_faces=num_faces, num_heads=n_head
        )

    def forward(self, x, temperature=1.0):
        x = x + self.attn(self.ln1(x))

        x_norm = self.ln2(x)
        x = x + self.tropical_ffn(x_norm, temperature)
        return x


class TropicalTransformer(nn.Module):
    def __init__(self, vocab_size, d_model, n_head, num_faces, n_layer, context_len):
        super().__init__()
        self.context_len = context_len

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(context_len, d_model)

        self.blocks = nn.ModuleList(
            [
                GeometricTransformerBlock(d_model, n_head, num_faces, context_len)
                for _ in range(n_layer)
            ]
        )

        self.ln_f = nn.LayerNorm(d_model)

        self.lm_head_polytope = TropicalPolytopeLayer(d_model, num_faces, vocab_size)
        self.bias = nn.Parameter(torch.zeros(vocab_size))

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, temperature=1.0):
        B, T = idx.size()
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)

        x = self.token_embedding(idx) + self.position_embedding(pos)

        for block in self.blocks:
            x = block(x, temperature)

        x = self.ln_f(x)

        logits = self.lm_head_polytope(x, temperature) + self.bias
        return logits


def generate_text(model, loader, prompt, device, max_len=30, temp=0.1):
    model.eval()
    print(f"generation prompt: '{prompt}'")

    context_ids = loader.tokenizer.encode(prompt).ids

    with torch.no_grad():
        for token_id in context_ids:
            inp = torch.tensor([[token_id]], device=device)
            _ = model(inp, temperature=temp)

    output_ids = context_ids[:]
    current_token = torch.tensor([[output_ids[-1]]], device=device)

    for _ in range(max_len):
        with torch.no_grad():
            logits = model(current_token, temperature=temp)
            logits = logits[0, 0, :]
            vals, idxs = torch.topk(logits, 5)
            probs = torch.softmax(vals, dim=-1)
            next_idx = idxs[torch.multinomial(probs, 1).item()].item()

            if next_idx == loader.tokenizer.token_to_id("[EOS]"):
                break
            output_ids.append(next_idx)
            current_token = torch.tensor([[next_idx]], device=device)

    return loader.tokenizer.decode(output_ids)


def save_checkpoint(model, optimizer, tokenizer, config, filepath="htm_checkpoint.pt"):
    print(f"saving checkpoint to {filepath}...")

    tokenizer.save(f"{filepath}.tokenizer.json")

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": config,
        "tokenizer_path": f"{filepath}.tokenizer.json",
    }
    torch.save(checkpoint, filepath)
    print("saved")


def run_inference_from_model(model, loader):
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    prompts = [
        "One day I would like to",
        "Sometimes  I wonder",
        "She was trying to learn",
    ]
    for p in prompts:
        print(f"{generate_text(model, loader, p, DEVICE)}")


def main():
    EMBED_DIM = 256
    NUM_LAYERS = 7
    NUM_FACES = 22
    BATCH_SIZE = 23
    EPOCHS = 1
    CONTEXT_LEN = 128
    NUM_HEADS = 16
    VOCAB_SIZE = 10000
    DATA_SUBSET = 220000

    loader = TinyStoriesLoader(
        context_length=CONTEXT_LEN, vocab_size=VOCAB_SIZE, data_subset=DATA_SUBSET
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device: ", device)

    model = TropicalTransformer(
        vocab_size=loader.vocab_size,
        d_model=EMBED_DIM,
        n_head=NUM_HEADS,
        num_faces=NUM_FACES,
        n_layer=NUM_LAYERS,
        context_len=CONTEXT_LEN,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-3)
    criterion = torch.nn.CrossEntropyLoss()

    config = {
        "d_model": EMBED_DIM,
        "num_layers": NUM_LAYERS,
        "num_faces": NUM_FACES,
        "vocab_size": loader.vocab_size,
        "context_len": CONTEXT_LEN,
    }

    print(f"# model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("starting training...")

    results = []

    total_batches = loader.get_num_batches(BATCH_SIZE)

    log_interval = 25

    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0
        batches = 0
        running_loss = 0

        current_temp = 2.0 * (1 - batches / total_batches) + 0.05

        for x_batch, y_batch in loader.get_batches(BATCH_SIZE):
            current_temp = 2.0 * (1 - batches / total_batches) + 0.05
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            logits = model(x_batch, temperature=current_temp)

            loss = criterion(logits.view(-1, loader.vocab_size), y_batch.view(-1))

            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            running_loss += loss.item()
            batches += 1

            if (batches + 1) % log_interval == 0:
                avg_loss = running_loss / log_interval

                print(
                    f"   batch {batches}/{total_batches} | Temp: {current_temp:.2f} | Loss: {avg_loss:.4f}"
                )
                results.append(
                    {
                        "run_id": RUN_ID,
                        "dataset": "tiny_stories",
                        "vocab_size": loader.vocab_size,
                        "total_tokens": len(loader.data_tokens),
                        "model": "tropical",
                        "emdeb_dim": EMBED_DIM,
                        "num_layers": NUM_LAYERS,
                        "num_faces": NUM_FACES,
                        "num_heads": NUM_HEADS,
                        "num_params": sum(p.numel() for p in model.parameters()),
                        "batch_size": BATCH_SIZE,
                        "batch": batches,
                        "total_batches": total_batches,
                        "prop_batches": round(batches / total_batches, 3),
                        "epoch": epoch,
                        "temp": current_temp,
                        "loss": round(avg_loss, 5),
                    }
                )

                results_df = pd.DataFrame(results)
                results_df.to_csv(
                    f"output/train_stats_tropical_run-{RUN_ID}.csv", index=False
                )
                running_loss = 0

        save_checkpoint(
            model,
            optimizer,
            loader.tokenizer,
            config,
            filepath=f"checkpoints/tropical_run-{RUN_ID}_latest.pt",
        )

        print(
            f"epoch {epoch + 1}/{EPOCHS} | Temp: {current_temp:.2f} | Loss: {total_loss / batches:.4f}"
        )

        run_inference_from_model(model, loader)

    save_checkpoint(
        model,
        optimizer,
        loader.tokenizer,
        config,
        filepath=f"checkpoints/tropical_run-{RUN_ID}_final.pt",
    )

    print("finished training")


main()
