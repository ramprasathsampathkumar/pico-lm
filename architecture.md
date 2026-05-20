# PicoGPT — Architecture

A walkthrough of every design decision in this codebase, from bytes to generated text.

---

## 30-second overview

```
Raw text  →  character IDs  →  embeddings  →  6× Transformer blocks  →  logits  →  next character
```

The model learns by predicting the next character at every position simultaneously.
At inference, it samples one character at a time and feeds it back as new input.

---

## 1. Tokenizer

**Type:** Character-level (no library needed)

```
"Hello" → [30, 21, 37, 37, 41]
[30, 21, 37, 37, 41] → "Hello"
```

The vocabulary is every unique character in Tiny Shakespeare: 65 characters including
uppercase, lowercase, punctuation, and newline.

**Why character-level?**  
No external dependency. Every token is a single byte of text, so the vocabulary is
tiny (65 vs. GPT-4's 100,277). The model must learn to spell words from scratch, which
makes the learning problem visible and educational. Production models use Byte-Pair
Encoding (BPE) — same concept, learned subword units.

---

## 2. Data loader

**Training objective:** Next-token prediction (causal language modelling)

```
input:  [t0, t1, t2, t3, t4, t5, t6, t7]    (block_size = 8 here)
target: [t1, t2, t3, t4, t5, t6, t7, t8]
```

One block of `T` tokens contains `T` separate training examples — one prediction task
per position. This is why language model training is so data-efficient.

**Key hyperparameters:**
- `block_size = 256` — context window; the model never sees more than 256 characters at once
- `batch_size = 64` — 64 independent sequences processed in parallel each step
- 90 / 10 train / val split

---

## 3. Embedding layer

Two learned tables, added together before the first Transformer block:

```
Token embedding:    vocab_size  × n_embd   =   65 × 384   =  24,960 params
Positional embedding: block_size × n_embd  =  256 × 384   =  98,304 params
```

The token embedding maps each character ID to a 384-dimensional vector.
The positional embedding maps each position (0–255) to a 384-dimensional vector.
Adding them gives the model both identity and position information simultaneously.

**Weight tying:** The output projection (`head`) shares weights with `token_emb`.
The same matrix that maps character IDs → vectors at the input is transposed to map
vectors → logits at the output. This is standard in GPT-2, saves ~24,960 parameters,
and improves generalisation because the input and output spaces are forced to agree.

---

## 4. Single-head self-attention

The core mechanism that lets tokens communicate across the sequence.

```python
# For each token, produce three vectors:
Q = x @ W_Q    # "What am I looking for?"
K = x @ W_K    # "What do I contain?"
V = x @ W_V    # "What will I send if attended to?"

# Compute pairwise relevance scores:
scores = Q @ K.T / sqrt(head_size)    # (T, T)

# Block future positions (causal mask):
scores = masked_fill(scores, future_positions, -inf)

# Normalise to a probability distribution:
weights = softmax(scores)             # (T, T)  — each row sums to 1

# Weighted mix of values:
output = weights @ V                  # (T, head_size)
```

**Why scale by `1/√head_size`?**  
Without scaling, the dot products grow large as `head_size` increases, pushing softmax
into saturation (near-zero gradients). The scale keeps variance stable at initialisation.

**Why causal masking?**  
During training, all positions are processed simultaneously for efficiency. The mask
enforces the constraint that position `i` can only attend to positions `≤ i`, mirroring
inference where future tokens don't yet exist.

---

## 5. Multi-head attention

```
n_heads = 6,  head_size = 384 / 6 = 64

head_0(x) → (B, T, 64)
head_1(x) → (B, T, 64)
...
head_5(x) → (B, T, 64)

concat    → (B, T, 384)
linear    → (B, T, 384)   ← projection back to model dimension
```

Each head operates on a 64-dim subspace and specialises independently.
One head might track syntactic agreement, another coreference, another positional
proximity. The projection layer mixes the specialised outputs back into a single stream.

**Params per MHA block:**
- 6 heads × (Q + K + V): `6 × 3 × 384 × 64` = 442,368
- Output projection: `384 × 384` = 147,456
- **Total: ~590k per block**

---

## 6. Feed-forward network (FFN)

Applied independently to each token after attention:

```
384 → 1,536 → 384
     (4× expansion)
```

```python
FFN(x) = Linear(GELU(Linear(x, 4 × n_embd)), n_embd)
```

**Why 4×?** GPT-2's original design. The expansion gives the network a large
intermediate space to "think" in before projecting back. Most of a transformer's
factual recall is believed to live in the FFN weights.

**Why GELU?** Smoother than ReLU (non-zero gradient for slightly negative inputs),
empirically better for transformer training.

**Params per FFN block:** `384×1536 + 1536×384` = 1,179,648

---

## 7. Transformer block

One block = attention + FFN, both with pre-LayerNorm and residual connections.

```
x → LayerNorm → MultiHeadAttention → + x   (residual)
              → LayerNorm → FFN         → + x   (residual)
```

**Pre-LayerNorm (vs original "post-LN"):**  
Normalise the input *before* each sublayer rather than after. This keeps gradients
well-scaled throughout the depth and makes training more stable, especially at the
start.

**Residual connections:**  
`x = x + sublayer(norm(x))`. The skip path lets gradients flow directly from the
loss back to early layers without passing through the sublayer, which is why very
deep networks (6+ layers) are trainable at all.

**Params per block:** ~590k (attention) + ~1.18M (FFN) + LayerNorm terms = **~1.77M**

---

## 8. Full model — parameter count

```
Token embedding:       65  × 384         =     24,960
Positional embedding: 256  × 384         =     98,304
6 × Transformer block  (each ~1.77M)     =  10,627,584
Final LayerNorm:       2   × 384         =        768
Output projection:    shared with token_emb  (0 extra)
─────────────────────────────────────────────────────
Total                                    = 10,751,616  ≈ 10.76M params
```

Each parameter is a single float32 (4 bytes), so the model is `10.76M × 4 = 43MB`
of pure weights. The saved `.safetensors` file is 52.5MB (includes metadata and alignment padding).

---

## 9. Training loop

**Optimiser:** AdamW with decoupled weight decay
- Learning rate: `3e-4` (peak)
- Weight decay: `0.1`
- Betas: `(0.9, 0.95)` — standard for transformers

**LR schedule:** Linear warmup → cosine decay
```
Steps 0–100:    lr ramps from 0 → 3e-4   (warmup prevents early instability)
Steps 100–5000: lr follows cosine curve → 3e-5
```

**Gradient clipping:** `max_norm = 1.0`
Caps the global gradient norm before each optimiser step. Prevents the rare but
catastrophic "gradient explosion" where a bad batch sends weights to infinity.

**Loss:** Cross-entropy between predicted logits and actual next tokens.
A random model scores `ln(65) ≈ 4.17`. A well-trained model approaches `~1.48`.

---

## 10. Inference — generation algorithm

```python
for _ in range(max_new_tokens):
    # 1. Truncate context to block_size (sliding window)
    context = tokens[-256:]

    # 2. Forward pass → logits for next position only
    logits = model(context)[-1]        # shape: (vocab_size,)

    # 3. Apply temperature
    logits = logits / temperature      # <1 sharpens, >1 flattens

    # 4. Top-k filtering (optional)
    #    Zero out all tokens except the k most likely
    logits[rank > k] = -inf

    # 5. Sample
    next_token = multinomial(softmax(logits))

    # 6. Append and repeat
    tokens.append(next_token)
```

**Temperature:** divides the logits before softmax.
- `0.1–0.4` — near-deterministic, can loop
- `0.7–0.9` — good balance (default 0.8)
- `1.0–1.5` — creative but incoherent

**Top-k:** restricts sampling to only the k highest-probability tokens, preventing
rare "accident" tokens while preserving variety. `top_k=40` is a safe default.

---

## 11. Model serialisation — SafeTensors

Trained weights are saved as `.safetensors`, not `.pt` / `.pkl`.

| Format | Pickle | Arbitrary code on load | Memory-mappable |
|--------|--------|----------------------|-----------------|
| `.pt` | Yes | Yes (security risk) | No |
| `.safetensors` | No | No | Yes |

**Weight-tying complication:**  
`token_emb.weight` and `head.weight` are the same tensor object in memory.
`safetensors` saves each unique tensor only once (under `head.weight`).
On load, the alias must be restored manually:

```python
state_dict = load_file('pico_lm.safetensors')
state_dict['token_emb.weight'] = state_dict['head.weight']
model.load_state_dict(state_dict)
```

---

## 12. Chat interface — app.py

`app.py` is self-contained: it redeclares all model classes (no import from the notebook)
and rebuilds the tokenizer by reading `input.txt`. This keeps it runnable independently
of Jupyter.

The Gradio `ChatInterface` treats each user message as a text prompt; the model
generates a continuation and returns only the newly generated characters as the response.
