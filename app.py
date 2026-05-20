"""PicoGPT — Gradio chat interface for the character-level GPT model."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import gradio as gr
from safetensors.torch import load_file

# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
device = "mps" if torch.backends.mps.is_available() else "cpu"

# ---------------------------------------------------------------------------
# Tokenizer — rebuild from the same character set as training
# ---------------------------------------------------------------------------
with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()

chars      = sorted(set(text))
vocab_size = len(chars)
stoi       = {c: i for i, c in enumerate(chars)}
itos       = {i: c for i, c in enumerate(chars)}

def encode(s: str) -> list[int]:
    return [stoi[c] for c in s if c in stoi]

def decode(ids: list[int]) -> str:
    return "".join(itos[i] for i in ids)

# ---------------------------------------------------------------------------
# Model architecture (identical to notebook)
# ---------------------------------------------------------------------------
block_size = 256

class SingleHeadAttention(nn.Module):
    def __init__(self, n_embd, head_size, block_size, dropout=0.1):
        super().__init__()
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k   = self.key(x)
        q   = self.query(x)
        v   = self.value(x)
        scale = k.shape[-1] ** -0.5
        wei   = q @ k.transpose(-2, -1) * scale
        wei   = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei   = F.softmax(wei, dim=-1)
        wei   = self.dropout(wei)
        return wei @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_heads, block_size, dropout=0.1):
        super().__init__()
        head_size  = n_embd // n_heads
        self.heads = nn.ModuleList([
            SingleHeadAttention(n_embd, head_size, block_size, dropout)
            for _ in range(n_heads)
        ])
        self.proj    = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, n_embd, n_heads, block_size, dropout=0.1):
        super().__init__()
        self.ln1  = nn.LayerNorm(n_embd)
        self.attn = MultiHeadAttention(n_embd, n_heads, block_size, dropout)
        self.ln2  = nn.LayerNorm(n_embd)
        self.ffn  = FeedForward(n_embd, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class PicoGPT(nn.Module):
    def __init__(self, vocab_size, n_embd, n_heads, n_layers, block_size, dropout=0.1):
        super().__init__()
        self.block_size = block_size
        self.token_emb  = nn.Embedding(vocab_size, n_embd)
        self.pos_emb    = nn.Embedding(block_size, n_embd)
        self.drop       = nn.Dropout(dropout)
        self.blocks     = nn.Sequential(*[
            TransformerBlock(n_embd, n_heads, block_size, dropout)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)
        self.head.weight = self.token_emb.weight

    def forward(self, idx, targets=None):
        B, T   = idx.shape
        tok    = self.token_emb(idx)
        pos    = self.pos_emb(torch.arange(T, device=idx.device))
        x      = self.drop(tok + pos)
        x      = self.blocks(x)
        x      = self.ln_f(x)
        logits = self.head(x)
        loss   = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond  = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits    = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs    = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx      = torch.cat([idx, idx_next], dim=1)
        return idx

# ---------------------------------------------------------------------------
# Load weights
# ---------------------------------------------------------------------------
model = PicoGPT(
    vocab_size = vocab_size,
    n_embd     = 384,
    n_heads    = 6,
    n_layers   = 6,
    block_size = block_size,
    dropout    = 0.0,
).to(device)

state_dict = load_file("pico_lm.safetensors", device=device)
state_dict["token_emb.weight"] = state_dict["head.weight"]
model.load_state_dict(state_dict)
model.eval()
print(f"PicoGPT loaded on {device}  ({sum(p.numel() for p in model.parameters()):,} params)")

# ---------------------------------------------------------------------------
# Inference helper
# ---------------------------------------------------------------------------
def run_model(prompt: str, max_tokens: int, temperature: float, top_k: int) -> str:
    if prompt.strip():
        ctx = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
    else:
        ctx = torch.zeros((1, 1), dtype=torch.long, device=device)

    out_ids   = model.generate(ctx, max_tokens, temperature=temperature, top_k=top_k)
    full_text = decode(out_ids[0].tolist())
    return full_text[len(prompt):]   # return only the newly generated part

# ---------------------------------------------------------------------------
# Chat function
# ---------------------------------------------------------------------------
def chat_fn(message: str, history, temperature: float, top_k: int, max_tokens: int):
    if not message.strip():
        return ""
    return run_model(message, max_tokens, temperature, int(top_k))

# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------
DESCRIPTION = """\
**PicoGPT** is a ~10M parameter character-level language model, \
trained entirely on [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) \
and built from scratch with pure PyTorch.

Type any text prompt — PicoGPT will continue it in Shakespearean style.
"""

EXAMPLES = [
    ["HAMLET:",              0.8, 40, 200],
    ["To be, or not to be", 0.8, 40, 200],
    ["ROMEO:",              0.8, 40, 200],
    ["Once upon a time",    1.0, 50, 200],
    ["KING HENRY:",         0.6, 20, 200],
]

with gr.Blocks(title="PicoGPT") as demo:

    gr.Markdown("# PicoGPT")
    gr.Markdown(DESCRIPTION)

    gr.ChatInterface(
        fn=chat_fn,
        chatbot=gr.Chatbot(
            label="PicoGPT",
            height=460,
            placeholder="*Your prompt will appear here, followed by PicoGPT's continuation.*",
        ),
        textbox=gr.Textbox(
            placeholder='Try: "HAMLET:" or "To be, or not to be"',
            label="Prompt",
            lines=2,
            submit_btn="Generate",
        ),
        additional_inputs=[
            gr.Slider(0.1, 2.0, value=0.8, step=0.05,
                      label="Temperature — higher = more creative / unpredictable"),
            gr.Slider(1,   100, value=40,  step=1,
                      label="Top-k — restrict sampling to top k tokens"),
            gr.Slider(50,  500, value=200, step=10,
                      label="Max new tokens"),
        ],
        additional_inputs_accordion=gr.Accordion("Generation settings", open=False),
        examples=EXAMPLES,
    )

    gr.Markdown(
        "_Built for learning — every component (tokenizer, attention, FFN, training loop) "
        "written from scratch. Trained on Apple Silicon M4 with MPS._"
    )

if __name__ == "__main__":
    demo.launch(
        inbrowser=True,
        theme=gr.themes.Soft(),
    )
