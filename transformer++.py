import math
import time
import uuid

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import TinyStoriesLoader

RUN_ID = str(uuid.uuid4())[:5]


class Config:
    def __init__(
        self,
        vocab_size=10000,
        dim=512,
        n_layers=8,
        n_heads=8,
        context_length=256,
        batch_size=64,
        learning_rate=0.001,
        n_epochs=1,
    ):
        self.vocab_size = vocab_size
        self.dim = dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.hidden_dim = int(2 * dim / 3) * 4
        self.context_length = context_length
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.device = "cuda" if torch.cuda.is_available() else "cpu"


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def precompute_freqs_cis(dim, end, theta=10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis


def apply_rotary_emb(xq, xk, freqs_cis):
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))

    freqs_cis = freqs_cis[: xq.shape[1]].view(1, xq.shape[1], 1, xq.shape[3] // 2)

    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)

    return xq_out.type_as(xq), xk_out.type_as(xk)


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)  # Gate
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)  # Down
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)  # Up

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim

        self.wq = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.wk = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.wv = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.wo = nn.Linear(cfg.dim, cfg.dim, bias=False)

    def forward(self, x, freqs_cis):
        B, T, C = x.shape

        xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)

        xq = xq.view(B, T, self.n_heads, self.head_dim)
        xk = xk.view(B, T, self.n_heads, self.head_dim)
        xv = xv.view(B, T, self.n_heads, self.head_dim)

        xq, xk = apply_rotary_emb(xq, xk, freqs_cis)

        xq, xk, xv = xq.transpose(1, 2), xk.transpose(1, 2), xv.transpose(1, 2)

        out = F.scaled_dot_product_attention(xq, xk, xv, is_causal=True)

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.wo(out)


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attention = CausalSelfAttention(cfg)
        self.feed_forward = SwiGLU(cfg.dim, cfg.hidden_dim)
        self.attention_norm = RMSNorm(cfg.dim)
        self.ffn_norm = RMSNorm(cfg.dim)

    def forward(self, x, freqs_cis):
        h = x + self.attention(self.attention_norm(x), freqs_cis)
        out = h + self.feed_forward(self.ffn_norm(h))
        return out


class TransformerPlusPlus(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.dim)

        self.layers = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg.n_layers)]
        )

        self.norm = RMSNorm(cfg.dim)

        self.output = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.token_emb.weight = self.output.weight  # Weight Tying

        self.freqs_cis = precompute_freqs_cis(
            cfg.dim // cfg.n_heads, cfg.context_length * 2
        )

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.token_emb(idx)

        freqs_cis = self.freqs_cis[:T].to(x.device)

        for layer in self.layers:
            x = layer(x, freqs_cis)

        x = self.norm(x)
        logits = self.output(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.context_length :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


def train():
    VOCAB_SIZE = 10000
    DATA_SUBSET = 220000

    cfg = Config(
        vocab_size=VOCAB_SIZE,
        context_length=128,
        n_layers=9,
        n_heads=16,
        dim=1024,
        learning_rate=0.001,
        batch_size=600,
    )

    log_interval = 10

    print(f"initializing Transformer++ on {cfg.device}...")

    loader = TinyStoriesLoader(
        context_length=cfg.context_length,
        vocab_size=cfg.vocab_size,
        data_subset=DATA_SUBSET,
    )

    model = TransformerPlusPlus(cfg).to(cfg.device)
    print(f"Model Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=1e-3
    )

    model.train()
    step = 0
    t0 = time.time()

    results = []

    for epoch in range(cfg.n_epochs):
        batch_iter = loader.get_batches(batch_size=cfg.batch_size)
        total_batches = loader.get_num_batches(cfg.batch_size)

        running_loss = 0

        print(f"\n--- Epoch {epoch + 1}/{cfg.n_epochs} ---")

        for X, Y in batch_iter:
            X, Y = X.to(cfg.device), Y.to(cfg.device)

            _, loss = model(X, Y)

            running_loss += loss.item()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            step += 1
            if step % log_interval == 0:
                dt = time.time() - t0
                tokens_per_sec = (
                    cfg.batch_size * cfg.context_length * log_interval
                ) / dt

                avg_loss = running_loss / log_interval
                print(f"Step {step} / {total_batches} | Loss: {avg_loss:.4f}")
                t0 = time.time()
                results.append(
                    {
                        "run_id": RUN_ID,
                        "dataset": "tiny_stories",
                        "vocab_size": loader.vocab_size,
                        "total_tokens": len(loader.data_tokens),
                        "model": "transformer++",
                        "emdeb_dim": cfg.dim,
                        "num_layers": cfg.n_layers,
                        "num_heads": cfg.n_heads,
                        "num_params": sum(p.numel() for p in model.parameters()),
                        "batch_size": cfg.batch_size,
                        "batch": step,
                        "total_batches": total_batches,
                        "prop_batches": round(step / total_batches, 3),
                        "epoch": epoch,
                        "loss": round(avg_loss, 5),
                    }
                )

                results_df = pd.DataFrame(results)
                results_df.to_csv(
                    f"output/train_stats_transformer++_run-{RUN_ID}.csv", index=False
                )
                running_loss = 0

            # generation every 500 steps
            # if step % 500 == 0:
            #     model.eval()
            #     start_ids = torch.tensor(
            #         [[1]], device=cfg.device
            #     )  # Assuming 1 is start/padding
            #     output = model.generate(start_ids, max_new_tokens=100, temperature=0.8)
            #     print(
            #         "\n[Generated]:", loader.tokenizer.decode(output[0].cpu().numpy())
            #     )
            #     print("-" * 50 + "\n")
            #     model.train()

    torch.save(model.state_dict(), f"checkpoints/transformer++_run-{RUN_ID}.pt")
    print("training complete")


train()
