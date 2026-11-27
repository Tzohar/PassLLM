import hashlib
import math
import string
from pathlib import Path
from typing import Dict

import torch

from src.config import Config


_MASK_CACHE = {}
_TOKEN_CHAR_LEN_CACHE = {}
_VOCAB_META_CACHE = {}


def _normalize_chars(chars: str) -> str:
    if not chars:
        return ""
    return "".join(sorted(set(chars)))


def _meta_file_path(cache_dir: str, true_vocab_size: int, blacklist: str) -> Path:
    norm = _normalize_chars(blacklist)
    if not norm:
        tag = "default"
    else:
        tag = hashlib.md5(norm.encode("utf-8")).hexdigest()[:10]
    return Path(cache_dir) / f"vocab_meta_{true_vocab_size}_{tag}.pt"


def _build_vocab_metadata(
    tokenizer, true_vocab_size: int, blacklist: str, device: torch.device
) -> Dict[str, torch.Tensor]:
    u_set = set(string.ascii_uppercase)
    l_set = set(string.ascii_lowercase)
    d_set = set(string.digits)
    s_set = set(string.punctuation)
    all_allowed_chars = u_set | l_set | d_set | s_set
    blacklist_set = set(_normalize_chars(blacklist))

    valid_mask = torch.zeros((true_vocab_size,), dtype=torch.bool, device=device)
    char_lens = torch.zeros((true_vocab_size,), dtype=torch.long, device=device)
    upper_counts = torch.zeros((true_vocab_size,), dtype=torch.long, device=device)
    lower_counts = torch.zeros((true_vocab_size,), dtype=torch.long, device=device)
    digit_counts = torch.zeros((true_vocab_size,), dtype=torch.long, device=device)
    symbol_counts = torch.zeros((true_vocab_size,), dtype=torch.long, device=device)

    all_token_ids = [[i] for i in range(true_vocab_size)]
    all_texts = tokenizer.batch_decode(all_token_ids)

    for token_id, text in enumerate(all_texts):
        clean_text = text.strip()
        if not clean_text:
            continue

        if any(c in blacklist_set or c not in all_allowed_chars for c in text):
            continue

        valid_mask[token_id] = True
        char_lens[token_id] = len(clean_text)

        up = 0
        lo = 0
        di = 0
        sy = 0
        for c in clean_text:
            if c in l_set:
                lo += 1
            elif c in u_set:
                up += 1
            elif c in d_set:
                di += 1
            elif c in s_set:
                sy += 1

        upper_counts[token_id] = up
        lower_counts[token_id] = lo
        digit_counts[token_id] = di
        symbol_counts[token_id] = sy

    return {
        "valid_mask": valid_mask,
        "char_lens": char_lens,
        "upper_counts": upper_counts,
        "lower_counts": lower_counts,
        "digit_counts": digit_counts,
        "symbol_counts": symbol_counts,
        "all_texts": all_texts,
    }


def precompute_vocab_metadata(
    tokenizer, true_vocab_size: int, cache_dir: str = None, blacklist: str = None
) -> str:
    cache_dir = cache_dir or str(getattr(Config, "VOCAB_CACHE_DIR", "./models/vocab_cache"))
    blacklist = _normalize_chars(
        blacklist if blacklist is not None else getattr(Config, "VOCAB_BLACKLIST", "")
    )
    meta = _build_vocab_metadata(tokenizer, true_vocab_size, blacklist, device=torch.device("cpu"))

    path = _meta_file_path(cache_dir, true_vocab_size, blacklist)
    path.parent.mkdir(parents=True, exist_ok=True)
    cpu_meta = {
        k: (v.cpu() if isinstance(v, torch.Tensor) else v)
        for k, v in meta.items()
    }
    torch.save(cpu_meta, path)
    return str(path)


def _get_vocab_metadata(tokenizer, true_vocab_size: int, device, blacklist: str = None):
    blacklist = _normalize_chars(
        blacklist if blacklist is not None else getattr(Config, "VOCAB_BLACKLIST", "")
    )
    cache_dir = str(getattr(Config, "VOCAB_CACHE_DIR", "./models/vocab_cache"))
    cache_key = (true_vocab_size, str(device), blacklist)
    if cache_key in _VOCAB_META_CACHE:
        return _VOCAB_META_CACHE[cache_key]

    meta_path = _meta_file_path(cache_dir, true_vocab_size, blacklist)
    if meta_path.exists():
        raw_meta = torch.load(meta_path, map_location="cpu", weights_only=False)
        meta = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in raw_meta.items()
        }
    else:
        meta = _build_vocab_metadata(tokenizer, true_vocab_size, device=device, blacklist=blacklist)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        cpu_meta = {
            k: (v.cpu() if isinstance(v, torch.Tensor) else v)
            for k, v in meta.items()
        }
        torch.save(cpu_meta, meta_path)

    _VOCAB_META_CACHE[cache_key] = meta
    return meta


def _apply_category_bias(applied: torch.Tensor, counts: torch.Tensor, bias: float) -> torch.Tensor:
    if bias == 0.0:
        return applied
    if math.isinf(bias) and bias < 0:
        return applied.masked_fill(counts > 0, float("-inf"))
    return applied + counts.to(torch.float32) * float(bias)


def get_alphanumeric_mask(tokenizer, true_vocab_size: int, device) -> torch.Tensor:
    bias_key = (
        float(Config.VOCAB_BIAS_UPPER),
        float(Config.VOCAB_BIAS_LOWER),
        float(Config.VOCAB_BIAS_DIGITS),
        float(Config.VOCAB_BIAS_SYMBOLS),
    )
    blacklist = _normalize_chars(getattr(Config, "VOCAB_BLACKLIST", ""))
    whitelist = _normalize_chars(getattr(Config, "VOCAB_WHITELIST", ""))
    cache_key = (true_vocab_size, str(device), bias_key, blacklist, whitelist)
    if cache_key in _MASK_CACHE:
        return _MASK_CACHE[cache_key]

    meta = _get_vocab_metadata(tokenizer, true_vocab_size, device, blacklist=blacklist)
    valid_mask = meta["valid_mask"]
    char_lens = meta["char_lens"].clamp_min(1).to(torch.float32)

    applied = torch.zeros((true_vocab_size,), dtype=torch.float32, device=device)
    applied = _apply_category_bias(applied, meta["upper_counts"], Config.VOCAB_BIAS_UPPER)
    applied = _apply_category_bias(applied, meta["lower_counts"], Config.VOCAB_BIAS_LOWER)
    applied = _apply_category_bias(applied, meta["digit_counts"], Config.VOCAB_BIAS_DIGITS)
    applied = _apply_category_bias(applied, meta["symbol_counts"], Config.VOCAB_BIAS_SYMBOLS)

    mask = torch.full((true_vocab_size,), float("-inf"), dtype=torch.float32, device=device)
    mask_values = applied / char_lens
    mask[valid_mask] = mask_values[valid_mask]

    if whitelist and "all_texts" in meta:
        whitelist_set = set(whitelist)
        blacklist_set = set(blacklist)
        for token_id, text in enumerate(meta["all_texts"]):
            clean_text = text.strip()
            if clean_text and not any(c in blacklist_set for c in text):
                if all(c in whitelist_set for c in clean_text):
                    mask[token_id] = 0.0

    if tokenizer.eos_token_id is not None:
        mask[tokenizer.eos_token_id] = 0.0

    _MASK_CACHE[cache_key] = mask
    return mask


def get_token_char_lengths(tokenizer, true_vocab_size: int, device) -> torch.Tensor:
    blacklist = _normalize_chars(getattr(Config, "VOCAB_BLACKLIST", ""))
    cache_key = (true_vocab_size, str(device), blacklist)
    if cache_key in _TOKEN_CHAR_LEN_CACHE:
        return _TOKEN_CHAR_LEN_CACHE[cache_key]

    meta = _get_vocab_metadata(tokenizer, true_vocab_size, device, blacklist=blacklist)
    lengths = meta["char_lens"]
    _TOKEN_CHAR_LEN_CACHE[cache_key] = lengths
    return lengths


def warm_vocab_constraint_cache(tokenizer, true_vocab_size: int, device):
    get_token_char_lengths(tokenizer, true_vocab_size, device)
    get_alphanumeric_mask(tokenizer, true_vocab_size, device)
