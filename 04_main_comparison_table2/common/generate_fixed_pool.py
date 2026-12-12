"""Generate fixed raw-attempt pools for native and released model adapters.

Causal models start from BOS; BART-style models use ``[BOS, MASK, EOS]``.
"""

import sys

# ~/.local's rdkit.Chem.PandasTools patches pandas.io.formats.format at
# import time, incompatible with this env's pandas -- keep off sys.path
sys.path = [p for p in sys.path if ".local" not in p]
import torch


def _trim_to_exact_nth_valid(raw_outputs, to_valid_fn, target_valid):
    """Trim batched output at the target-valid row.

    If the target is not reached, return all attempts and the observed valid
    count.
    """
    n_valid = 0
    for i, s in enumerate(raw_outputs):
        if to_valid_fn(s) is not None:
            n_valid += 1
            if n_valid == target_valid:
                return raw_outputs[: i + 1], n_valid
    return raw_outputs, n_valid


def _validate_until_valid_args(target_valid, max_attempts, batch_size):
    if not isinstance(target_valid, int) or target_valid <= 0:
        raise ValueError("target_valid must be a positive integer")
    if not isinstance(max_attempts, int) or max_attempts < target_valid:
        raise ValueError("max_attempts must be an integer >= target_valid")
    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")


def generate_until_valid_generic(
    sample_batch_fn, to_valid_fn, target_valid=25000, max_attempts=100000, batch_size=512
):
    """Collect valid outputs from a model-specific batched sampler."""
    _validate_until_valid_args(target_valid, max_attempts, batch_size)
    raw_outputs = []
    n_valid = 0
    while n_valid < target_valid and len(raw_outputs) < max_attempts:
        this_batch = min(batch_size, max_attempts - len(raw_outputs))
        batch = sample_batch_fn(this_batch)
        if len(batch) != this_batch:
            raise RuntimeError(f"sampler returned {len(batch)} rows; requested {this_batch}")
        raw_outputs.extend(batch)
        for s in batch:
            if to_valid_fn(s) is not None:
                n_valid += 1
    raw_outputs, n_valid = _trim_to_exact_nth_valid(raw_outputs, to_valid_fn, target_valid)
    censored = n_valid < target_valid
    return raw_outputs, n_valid, censored


@torch.no_grad()
def generate_until_valid_causal(
    model,
    tokenizer,
    to_valid_fn,
    target_valid=25000,
    max_attempts=100000,
    batch_size=256,
    max_new_tokens=200,
    temperature=1.0,
    top_p=0.95,
    seed=42,
    device="cuda",
):
    """Collect round-trip-valid causal samples from a BOS prompt.

    Stop at ``target_valid`` or ``max_attempts``. Returned attempts include
    invalid rows so fixed-attempt validity remains measurable.
    """
    _validate_until_valid_args(target_valid, max_attempts, batch_size)
    torch.manual_seed(seed)
    model.eval().to(device)
    bos_id = tokenizer.bos_token_id
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else bos_id
    forbidden = [[pad_id]]
    if tokenizer.mask_token_id is not None:
        forbidden.append([tokenizer.mask_token_id])

    raw_outputs, reached_eos = [], []
    n_valid = 0
    while n_valid < target_valid and len(raw_outputs) < max_attempts:
        this_batch = min(batch_size, max_attempts - len(raw_outputs))
        input_ids = torch.full((this_batch, 1), bos_id, dtype=torch.long, device=device)
        gen = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            top_k=0,
            bad_words_ids=forbidden,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
        )
        generated_part = gen[:, 1:]
        batch_reached_eos = (generated_part == eos_id).any(dim=1).tolist()
        decoded = tokenizer.batch_decode(generated_part, skip_special_tokens=True)
        raw_outputs.extend(decoded)
        reached_eos.extend(batch_reached_eos)
        for s in decoded:
            if to_valid_fn(s) is not None:
                n_valid += 1
    trimmed, n_valid = _trim_to_exact_nth_valid(raw_outputs, to_valid_fn, target_valid)
    reached_eos = reached_eos[: len(trimmed)]
    raw_outputs = trimmed
    censored = n_valid < target_valid
    return raw_outputs, reached_eos, n_valid, censored


@torch.no_grad()
def generate_until_valid_seq2seq(
    model,
    tokenizer,
    to_valid_fn,
    target_valid=25000,
    max_attempts=100000,
    batch_size=256,
    max_len=200,
    temperature=1.0,
    top_p=0.95,
    seed=42,
    device="cuda",
    min_new_tokens=None,
):
    """Collect valid seq2seq samples from ``[BOS, MASK, EOS]``.

    ``min_new_tokens`` is optional because some checkpoints emit EOS
    immediately on the all-masked prompt.
    """
    _validate_until_valid_args(target_valid, max_attempts, batch_size)
    torch.manual_seed(seed)
    model.eval().to(device)
    mask_id = tokenizer.mask_token_id
    bos_id = tokenizer.bos_token_id
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    prompt = [bos_id, mask_id, eos_id]

    raw_outputs, reached_eos = [], []
    n_valid = 0
    while n_valid < target_valid and len(raw_outputs) < max_attempts:
        this_batch = min(batch_size, max_attempts - len(raw_outputs))
        encoder_input_ids = torch.tensor([prompt] * this_batch, dtype=torch.long, device=device)
        attention_mask = torch.ones_like(encoder_input_ids)
        gen_kwargs = {}
        if min_new_tokens is not None:
            gen_kwargs["min_new_tokens"] = min_new_tokens
        gen = model.generate(
            input_ids=encoder_input_ids,
            attention_mask=attention_mask,
            decoder_start_token_id=eos_id,
            max_length=max_len + 2,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            top_k=0,
            bad_words_ids=[[mask_id], [pad_id]],
            eos_token_id=eos_id,
            pad_token_id=pad_id,
            **gen_kwargs,
        )
        decoder_tokens = gen[:, 1:]
        configured_len = max_len + 1
        if decoder_tokens.shape[1] >= configured_len:
            batch_reached_eos = (decoder_tokens[:, :-1] == eos_id).any(dim=1).tolist()
        else:
            batch_reached_eos = (decoder_tokens == eos_id).any(dim=1).tolist()
        decoded = tokenizer.batch_decode(gen, skip_special_tokens=True)
        raw_outputs.extend(decoded)
        reached_eos.extend(batch_reached_eos)
        for s in decoded:
            if to_valid_fn(s) is not None:
                n_valid += 1
    trimmed, n_valid = _trim_to_exact_nth_valid(raw_outputs, to_valid_fn, target_valid)
    reached_eos = reached_eos[: len(trimmed)]
    raw_outputs = trimmed
    censored = n_valid < target_valid
    return raw_outputs, reached_eos, n_valid, censored


@torch.no_grad()
def generate_fixed_pool_causal(
    model,
    tokenizer,
    n_attempts=10000,
    batch_size=256,
    max_new_tokens=200,
    temperature=1.0,
    top_p=0.95,
    seed=42,
    device="cuda",
):
    """Sample a fixed causal pool from a BOS prompt.

    Returns decoded strings and EOS status for every attempt. PAD and MASK are
    forbidden because decoding would otherwise hide them.
    """
    torch.manual_seed(seed)
    model.eval().to(device)
    bos_id = tokenizer.bos_token_id
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else bos_id
    forbidden = [[pad_id]]
    if tokenizer.mask_token_id is not None:
        forbidden.append([tokenizer.mask_token_id])

    raw_outputs, reached_eos = [], []
    n_done = 0
    while n_done < n_attempts:
        this_batch = min(batch_size, n_attempts - n_done)
        input_ids = torch.full((this_batch, 1), bos_id, dtype=torch.long, device=device)
        gen = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            top_k=0,
            bad_words_ids=forbidden,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
        )
        generated_part = gen[:, 1:]
        # Causal generation has no forced final EOS; inspect the full span.
        batch_reached_eos = (generated_part == eos_id).any(dim=1).tolist()
        decoded = tokenizer.batch_decode(generated_part, skip_special_tokens=True)
        raw_outputs.extend(decoded)
        reached_eos.extend(batch_reached_eos)
        n_done += this_batch
    return raw_outputs[:n_attempts], reached_eos[:n_attempts]


@torch.no_grad()
def generate_fixed_pool_seq2seq(
    model,
    tokenizer,
    n_attempts=10000,
    batch_size=256,
    max_len=200,
    temperature=1.0,
    top_p=0.95,
    seed=42,
    device="cuda",
    min_new_tokens=None,
):
    """Sample a fixed seq2seq pool with FragBART's native inference prompt.

    Uses ``[BOS, MASK, EOS]``, decoder-start EOS, no top-k truncation, and
    forbidden MASK/PAD output. Returns decoded strings and natural-EOS status.
    """
    torch.manual_seed(seed)
    model.eval().to(device)
    mask_id = tokenizer.mask_token_id
    bos_id = tokenizer.bos_token_id
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    prompt = [bos_id, mask_id, eos_id]

    raw_outputs, reached_eos = [], []
    n_done = 0
    while n_done < n_attempts:
        this_batch = min(batch_size, n_attempts - n_done)
        encoder_input_ids = torch.tensor([prompt] * this_batch, dtype=torch.long, device=device)
        attention_mask = torch.ones_like(encoder_input_ids)
        gen_kwargs = {}
        if min_new_tokens is not None:
            gen_kwargs["min_new_tokens"] = min_new_tokens
        gen = model.generate(
            input_ids=encoder_input_ids,
            attention_mask=attention_mask,
            decoder_start_token_id=eos_id,
            max_length=max_len + 2,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            top_k=0,
            bad_words_ids=[[mask_id], [pad_id]],
            eos_token_id=eos_id,
            pad_token_id=pad_id,
            **gen_kwargs,
        )
        # `gen` includes decoder_start_token (EOS) at position 0. BART's
        # forced_eos_token_id writes EOS at the last position whenever a
        # sequence hasn't finished naturally, so that position alone is
        # uninformative -- exclude it, but only when decoder_tokens
        # actually reached the full configured length (HF's generate()
        # returns a shorter tensor when every sequence finished early,
        # in which case there's no forced-eos slot and every position is
        # genuine natural-completion evidence).
        decoder_tokens = gen[:, 1:]
        configured_len = max_len + 1  # max_length=max_len+2 minus the leading decoder_start_token
        if decoder_tokens.shape[1] >= configured_len:
            batch_reached_eos = (decoder_tokens[:, :-1] == eos_id).any(dim=1).tolist()
        else:
            batch_reached_eos = (decoder_tokens == eos_id).any(dim=1).tolist()
        decoded = tokenizer.batch_decode(gen, skip_special_tokens=True)
        raw_outputs.extend(decoded)
        reached_eos.extend(batch_reached_eos)
        n_done += this_batch
    return raw_outputs[:n_attempts], reached_eos[:n_attempts]


import safe as sf

_safe_converter = sf.SAFEConverter()


def decoded_safe_to_smiles(safe_strings):
    """Decode SAFE strings with the native canonical converter.

    Failed decodes return ``None`` and remain invalid attempts.
    """
    out = []
    for s in safe_strings:
        s = s.strip().replace(" ", "")
        if not s:
            out.append(None)
            continue
        try:
            smi = _safe_converter.decoder(s, canonical=True)
        except Exception:
            smi = None
        out.append(smi if smi else None)
    return out
