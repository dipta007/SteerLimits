"""Model loading, activation capture, and batched greedy generation with steering edits."""

import contextlib

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteriaList


def load(hf_id, dtype=torch.bfloat16):
    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=dtype, device_map="auto")
    model.eval()
    return model, tokenizer


def decoder_layers(model):
    """The decoder layer list, also under the wrappers of multimodal models such as Gemma 3."""
    m = model
    for _ in range(4):
        if hasattr(m, "layers"):
            return m.layers
        m = next(getattr(m, a) for a in ("language_model", "model", "transformer") if hasattr(m, a))
    raise AttributeError(f"no decoder layers in {type(model).__name__}")


def encode(tokenizer, prompts):
    """Apply the chat template (one user turn, or a given conversation), keep one BOS, left-pad.

    Left padding keeps position -1 a real token in every row.
    """
    bos = tokenizer.bos_token_id
    adds_bos = bos is not None and tokenizer("a")["input_ids"][:1] == [bos]
    seqs = []
    for p in prompts:
        messages = [{"role": "user", "content": p}] if isinstance(p, str) else p
        text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if adds_bos and ids[:1] != [bos]:
            ids = [bos] + ids
        seqs.append(ids)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    n = max(len(s) for s in seqs)
    input_ids = torch.full((len(seqs), n), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        input_ids[i, n - len(s):] = torch.tensor(s)
        mask[i, n - len(s):] = 1
    return input_ids, mask


@torch.no_grad()
def last_token_activations(model, tokenizer, prompts, layers, batch_size=64):
    """Residual stream after each layer at the last input token, {layer: (n, d) float32}."""
    blocks = decoder_layers(model)
    store = {L: [] for L in layers}

    def hook(L):
        def fn(_module, _inputs, out):
            hidden = out[0] if isinstance(out, tuple) else out
            store[L].append(hidden[:, -1, :].float().cpu().numpy())
        return fn

    handles = [blocks[L].register_forward_hook(hook(L)) for L in layers]
    try:
        for s in range(0, len(prompts), batch_size):
            ids, mask = encode(tokenizer, prompts[s:s + batch_size])
            model(input_ids=ids.to(model.device), attention_mask=mask.to(model.device))
    finally:
        for h in handles:
            h.remove()
    return {L: np.concatenate(v) for L, v in store.items()}


@contextlib.contextmanager
def steering(model, edits):
    """Add a relative edit to the residual stream after each edited layer.

    edits is {layer: (B, d) tensor}, one row per batch row. Every position of row b receives
    ||h_b|| * edits[layer][b], where h_b is that row's residual at its newest position. The norm is
    recomputed at every forward call and separately per row.
    """
    blocks = decoder_layers(model)

    def hook(L):
        def fn(_module, _inputs, out):
            hidden = out[0] if isinstance(out, tuple) else out
            e = edits[L].to(device=hidden.device, dtype=hidden.dtype)
            ref = hidden[:, -1, :].float().norm(dim=-1, keepdim=True).to(hidden.dtype)
            # pads get the edit too; the attention mask hides them
            hidden = hidden + (e * ref).unsqueeze(1)
            return (hidden,) + tuple(out[1:]) if isinstance(out, tuple) else hidden
        return fn

    handles = [blocks[L].register_forward_hook(hook(L)) for L in edits]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


class LoopStop:
    """Stop a row once its last `window` tokens repeat exactly with a period of at most `max_period`.

    Checked every `every` steps after `min_new` new tokens. A window with an end or pad token belongs
    to a finished row and is ignored.
    """

    def __init__(self, n_prompt, stop_ids, window=128, max_period=32, every=16, min_new=256):
        self.n_prompt, self.stop_ids = n_prompt, sorted(set(stop_ids))
        self.window, self.max_period, self.every, self.min_new = window, max_period, every, min_new
        self.stopped = None

    def __call__(self, input_ids, scores=None, **kwargs):
        B, T = input_ids.shape
        if self.stopped is None:
            self.stopped = torch.zeros(B, dtype=torch.bool, device=input_ids.device)
        hit = torch.zeros(B, dtype=torch.bool, device=input_ids.device)
        new = T - self.n_prompt
        if new < self.min_new or new % self.every:
            return hit
        w, P = self.window, self.max_period
        x = input_ids[:, -(w + P):]
        last = x[:, -w:]
        for p in range(1, P + 1):
            hit |= (last == x[:, -w - p:x.shape[1] - p]).all(dim=1)
        hit &= ~torch.isin(x, torch.tensor(self.stop_ids, device=x.device)).any(dim=1)
        self.stopped |= hit
        return hit


def _eos_ids(model, tokenizer):
    e = model.generation_config.eos_token_id
    ids = list(e) if isinstance(e, (list, tuple)) else ([] if e is None else [e])
    return ids or [tokenizer.eos_token_id]


@torch.no_grad()
def _generate_batch(model, tokenizer, prompts, edits, max_new_tokens, loop_stop):
    ids, mask = encode(tokenizer, prompts)
    ids, mask = ids.to(model.device), mask.to(model.device)
    n_prompt = ids.shape[1]
    eos = _eos_ids(model, tokenizer)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos[0]
    stopper = LoopStop(n_prompt, eos + [pad]) if loop_stop else None
    extra = {"stopping_criteria": StoppingCriteriaList([stopper])} if stopper else {}
    with steering(model, edits):
        out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                             do_sample=False, pad_token_id=pad, **extra)
    gen = out[:, n_prompt:].cpu()
    looped = (stopper.stopped.cpu() if stopper is not None and stopper.stopped is not None
              else torch.zeros(len(prompts), dtype=torch.bool))
    results = []
    for i in range(len(prompts)):
        ends = torch.nonzero(torch.isin(gen[i], torch.tensor(eos))).flatten()
        pads = torch.nonzero(gen[i] == pad).flatten()
        if len(ends):
            n = int(ends[0]) + 1
        elif looped[i] and len(pads):
            n = int(pads[0])
        else:
            n = gen.shape[1]
        results.append({"text": tokenizer.decode(gen[i, :n], skip_special_tokens=True),
                        "truncated": bool(len(ends) == 0 and not looped[i]),
                        "loop_stopped": bool(looped[i]), "n_tokens": n})
    return results


def generate(model, tokenizer, requests, max_new_tokens, batch_size, loop_stop=True):
    """Greedy answers for many requests, in request order.

    A request is {"prompt": str or chat messages, "edit": {layer: (d,) array}}; an empty edit means
    no steering. Requests with different edits share a batch. Longest prompts go first, and a
    batch that runs out of memory is split in half.
    """
    lengths = [len(encode(tokenizer, [r["prompt"]])[0][0]) for r in requests]
    order = sorted(range(len(requests)), key=lambda i: -lengths[i])
    results = [None] * len(requests)

    def run(idx):
        chunk = [requests[i] for i in idx]
        layers = sorted({L for r in chunk for L in r["edit"]})
        edits = {}
        for L in layers:
            d = next(len(r["edit"][L]) for r in chunk if L in r["edit"])
            M = np.zeros((len(chunk), d), dtype=np.float32)
            for b, r in enumerate(chunk):
                if L in r["edit"]:
                    M[b] = r["edit"][L]
            edits[L] = torch.from_numpy(M)
        try:
            outs = _generate_batch(model, tokenizer, [r["prompt"] for r in chunk], edits,
                                   max_new_tokens, loop_stop)
        except RuntimeError as e:  # torch or cuDNN out of memory
            if len(idx) == 1 or "out of memory" not in str(e):
                raise
            torch.cuda.empty_cache()
            run(idx[:len(idx) // 2])
            run(idx[len(idx) // 2:])
            return
        for i, o in zip(idx, outs):
            results[i] = o

    for s in range(0, len(order), batch_size):
        run(order[s:s + batch_size])
    return results
