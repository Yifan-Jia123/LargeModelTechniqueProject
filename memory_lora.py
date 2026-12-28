"""Qwen2.5-0.5B lodging ranker. Requires the optional MLX environment."""

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx_lm import load
from mlx_lm.models.activations import swiglu

from memory_data import prompt

RANK = 8
SCALE = 8.0
SEED = 42
STEPS = 200
LR = 0.003
BATCH_SIZE = 32
WIDTH = 80


class Ranker:
    def __init__(self, base):
        model, self.tokenizer = load(str(base))
        self.net = model.model
        args = self.net.args
        if (args.model_type, args.num_hidden_layers, args.hidden_size,
                args.intermediate_size, args.tie_word_embeddings) != ("qwen2", 24, 896, 4864, True):
            raise ValueError("Expected unquantized Qwen2.5-0.5B-Instruct")
        self.net.freeze()
        # Score = next-token logit(Yes) - logit(No), using Qwen's tied LM head.
        yes, no = (self.tokenizer.encode(word)[0] for word in ("Yes", "No"))
        emb = self.net.embed_tokens.weight
        self.direction = emb[yes].astype(mx.float32) - emb[no].astype(mx.float32)
        self.offsets = {}
        self.features = None

    def encode(self, texts):
        # Right padding cannot affect a causal model at the last real token.
        tokens = [self.tokenizer.encode(text) for text in texts]
        # Fixed shapes also keep Metal's reduced-precision kernels identical
        # between a single request and a full validation pass.
        if any(len(t) > WIDTH for t in tokens):
            raise ValueError("Lodging prompt exceeds the model input template")
        tokens.extend([[0]] * (BATCH_SIZE - len(tokens)))
        ids = mx.array([t + [0] * (WIDTH - len(t)) for t in tokens])
        h = self.net.embed_tokens(ids)
        for layer in self.net.layers[:-1]:
            h = layer(h, mask="causal")
        layer = self.net.layers[-1]
        h = h + layer.self_attn(layer.input_layernorm(h), mask="causal")
        h = h[mx.arange(BATCH_SIZE), mx.array([len(t) - 1 for t in tokens])]
        x = layer.post_attention_layernorm(h)
        z = swiglu(layer.mlp.gate_proj(x), layer.mlp.up_proj(x))
        # Only down_proj receives LoRA. Its input and the base residual are frozen.
        residual = h + layer.mlp.down_proj(z)
        return z[:len(texts)].astype(mx.float32), residual[:len(texts)].astype(mx.float32)

    def prepare(self, texts):
        unseen = list(dict.fromkeys(t for t in texts if t not in self.offsets))
        if not unseen:
            return
        batches = [self.features] if self.features else []
        for i in range(0, len(unseen), BATCH_SIZE):
            batch = self.encode(unseen[i:i + BATCH_SIZE])
            mx.eval(batch)
            batches.append(batch)
        self.features = tuple(mx.concatenate(parts) for parts in zip(*batches))
        self.offsets.update({t: j for j, t in enumerate(unseen, len(self.offsets))})

    def scores(self, weights):
        z, residual = self.features
        if weights is not None:
            residual = residual + SCALE * ((z @ weights["a"]) @ weights["b"])
        return self.net.norm(residual) @ self.direction

    def fit(self, examples, steps=STEPS, seed=SEED):
        """Full-batch listwise cross-entropy. Each stay is one choice."""
        self.prepare(t for row in examples for t in row["prompts"])
        width = max(len(row["prompts"]) for row in examples)
        indices = [[self.offsets[t] for t in row["prompts"]] for row in examples]
        gather = mx.array([ids + [-1] * (width - len(ids)) for ids in indices])
        targets = mx.array([row["target"] for row in examples])
        mx.random.seed(seed)
        weights = {"a": mx.random.normal((4864, RANK)) / 4864**0.5,
                   "b": mx.zeros((RANK, 896))}
        optimizer = optim.Adam(learning_rate=LR)

        def loss(params):
            logits = mx.where(gather >= 0, self.scores(params)[gather], -1e9)
            return nn.losses.cross_entropy(logits, targets, reduction="mean")

        step = mx.value_and_grad(loss)
        history = []
        for i in range(steps):
            value, grads = step(weights)
            weights = optimizer.apply_gradients(grads, weights)
            mx.eval(weights, optimizer.state)
            if i % 10 == 0:
                history.append(value.item())
        history.append(loss(weights).item())
        return weights, history

    def chooser(self, path=None):
        weights = mx.load(str(path)) if path else None
        if path and (not isinstance(weights, dict) or set(weights) != {"a", "b"}
                     or weights["a"].shape != (4864, RANK) or weights["b"].shape != (RANK, 896)):
            raise ValueError("Expected a TravelPlanner lodging LoRA checkpoint")
        cache = {}

        def pick(q, tasks):
            groups = [[prompt(q, t["end"] - t["start"] + 1, h) for h in t["options"]]
                      for t in tasks]
            texts = [text for group in groups for text in group]
            if any(t not in cache for t in texts):
                self.prepare(texts)
                cache.update(zip(self.offsets, self.scores(weights).tolist()))
            return [max(range(len(g)), key=lambda j: cache[g[j]]) for g in groups]

        return pick
