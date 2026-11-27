from typing import Callable, List, Optional, Tuple
import torch
import torch.nn.functional as F
from transformers import LogitsProcessor, LogitsProcessorList
from transformers.cache_utils import DynamicCache
from src.config import Config
from src.vocab_constraints import get_alphanumeric_mask, get_token_char_lengths


def get_cache_layer(cache, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compatible KV-cache accessor across all Hugging Face transformers versions (including >=4.54 and 5.x).
    """
    if hasattr(cache, "layers"):
        layer = cache.layers[layer_idx]
        return layer.keys, layer.values
    if hasattr(cache, "key_cache"):
        return cache.key_cache[layer_idx], cache.value_cache[layer_idx]
    return cache[layer_idx]


def get_num_cache_layers(cache) -> int:
    if hasattr(cache, "layers"):
        return len(cache.layers)
    if hasattr(cache, "key_cache"):
        return len(cache.key_cache)
    return len(cache)


class AlphanumericMaskProcessor(LogitsProcessor):
    def __init__(self, mask: torch.Tensor):
        self.mask = mask

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        return scores + self.mask


class MinCharLengthEosBlocker(LogitsProcessor):
    def __init__(self, eos_token_id: int, token_char_lens: torch.Tensor, min_len: int, prompt_len: int = 0):
        self.eos_token_id = eos_token_id
        self.token_char_lens = token_char_lens
        self.min_len = min_len
        self.prompt_len = prompt_len

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.eos_token_id is None or self.min_len <= 0:
            return scores

        generated_ids = input_ids[:, self.prompt_len:]
        if generated_ids.shape[1] == 0:
            scores[:, self.eos_token_id] = float("-inf")
            return scores

        char_lens = self.token_char_lens[generated_ids].sum(dim=1)
        block_mask = char_lens < self.min_len
        if block_mask.any():
            scores[block_mask, self.eos_token_id] = float("-inf")
        return scores


def get_scheduled_beam_width(
    current_depth: int, depth: int, schedule: List[int], default_width: int = 100
) -> int:
    """
    Maps the current depth to a beam width in the schedule based on completion percentage.
    """
    if not schedule:
        return default_width

    progress = current_depth / max(1, depth)
    idx = int(progress * len(schedule))
    idx = max(0, min(idx, len(schedule) - 1))
    return schedule[idx]


def dynamic_beam_search(
    model,
    tokenizer,
    auxiliary_info_ids: torch.Tensor,
    depth: int = None,
    beam_width_schedule: List[int] = None,
    batch_size: int = None,
    epsilon: float = None,
    score_penalty: float = 0.0,
    min_password_length: int = None,
    max_password_length: int = None,
    stop_check: Optional[Callable[[], bool]] = None,
):
    if depth is None:
        depth = getattr(Config, "INFERENCE_DEPTH", 16)
    if beam_width_schedule is None:
        beam_width_schedule = Config.SCHEDULE_STANDARD
    if batch_size is None:
        batch_size = getattr(Config, "INFERENCE_BATCH_SIZE", 128)
    if epsilon is None:
        epsilon = getattr(Config, "EPSILON_END_PROB", 0.15)

    min_len = (
        int(min_password_length)
        if min_password_length is not None
        else int(getattr(Config, "MIN_PASSWORD_LENGTH", 8))
    )
    max_len = (
        int(max_password_length)
        if max_password_length is not None
        else int(getattr(Config, "MAX_PASSWORD_LENGTH", 16))
    )

    if getattr(Config, "USE_HF_BEAM_SEARCH", False):
        return _hf_beam_search_generate(
            model=model,
            tokenizer=tokenizer,
            auxiliary_info_ids=auxiliary_info_ids,
            depth=depth,
            beam_width_schedule=beam_width_schedule,
            score_penalty=score_penalty,
            min_len=min_len,
            max_len=max_len,
        )

    with torch.no_grad():
        outputs = model(input_ids=auxiliary_info_ids, use_cache=True)
        shared_kv_cache = outputs.past_key_values
        info_len = auxiliary_info_ids.shape[-1]
        next_token_logits = outputs.logits[:, -1, :]

    model_vocab_size = next_token_logits.shape[-1]
    alphanumeric_mask = get_alphanumeric_mask(tokenizer, model_vocab_size, model.device)
    token_char_lens = get_token_char_lengths(tokenizer, model_vocab_size, model.device)

    initial_log_probs = F.log_softmax(next_token_logits + alphanumeric_mask, dim=-1)
    current_k = min(
        get_scheduled_beam_width(0, depth, beam_width_schedule),
        int((initial_log_probs[0] > float("-inf")).sum().item()),
    )
    if current_k <= 0:
        return []

    top_k_log_probs, top_k_ids = torch.topk(initial_log_probs, k=current_k, dim=-1)

    beam_sequences = top_k_ids[0].unsqueeze(1)
    beam_scores = top_k_log_probs[0]
    beam_char_lens = token_char_lens[top_k_ids[0]]
    beam_pwd_cache = None

    final_candidates = []
    eos_id = tokenizer.eos_token_id
    log_epsilon = torch.log(torch.tensor(max(float(epsilon), 1e-12), dtype=torch.float32, device=model.device))
    num_shared_layers = get_num_cache_layers(shared_kv_cache)

    for depth_idx in range(depth):
        if stop_check is not None and stop_check():
            break

        current_beam_width = get_scheduled_beam_width(depth_idx, depth, beam_width_schedule)
        active_k = min(current_beam_width, beam_scores.shape[0])
        if active_k <= 0:
            break

        active_scores, active_idx = torch.topk(beam_scores, k=active_k)
        active_sequences = beam_sequences.index_select(0, active_idx)
        active_char_lens = beam_char_lens.index_select(0, active_idx)

        active_pwd_cache = None
        if beam_pwd_cache is not None:
            active_pwd_cache = [
                (k.index_select(0, active_idx), v.index_select(0, active_idx))
                for (k, v) in beam_pwd_cache
            ]

        cont_log_scores_batches = []
        cont_token_ids_batches = []
        cont_char_lens_batches = []
        next_pwd_cache_batches = None

        for i in range(0, active_k, batch_size):
            if stop_check is not None and stop_check():
                break

            batch_end = min(i + batch_size, active_k)
            local_len = batch_end - i

            batch_sequences = active_sequences[i:batch_end]
            batch_scores = active_scores[i:batch_end]
            batch_char_lens = active_char_lens[i:batch_end]

            expanded_cache = DynamicCache()

            if depth_idx == 0:
                for layer_idx in range(num_shared_layers):
                    k, v = get_cache_layer(shared_kv_cache, layer_idx)
                    k_expanded = k.expand(local_len, -1, -1, -1)
                    v_expanded = v.expand(local_len, -1, -1, -1)
                    expanded_cache.update(k_expanded, v_expanded, layer_idx)
            else:
                for layer_idx in range(num_shared_layers):
                    k_shared, v_shared = get_cache_layer(shared_kv_cache, layer_idx)
                    k_pii = k_shared.expand(local_len, -1, -1, -1)
                    v_pii = v_shared.expand(local_len, -1, -1, -1)

                    k_pwd = active_pwd_cache[layer_idx][0][i:batch_end]
                    v_pwd = active_pwd_cache[layer_idx][1][i:batch_end]

                    k_combined = torch.cat([k_pii, k_pwd], dim=2)
                    v_combined = torch.cat([v_pii, v_pwd], dim=2)

                    expanded_cache.update(k_combined, v_combined, layer_idx)

            batch_input_ids = batch_sequences[:, -1].unsqueeze(1)

            with torch.no_grad():
                outputs = model(
                    input_ids=batch_input_ids,
                    past_key_values=expanded_cache,
                    use_cache=True,
                )

            logits = outputs.logits[:, -1, :] + alphanumeric_mask
            log_probs = F.log_softmax(logits, dim=-1)
            expand_k = min(current_beam_width, log_probs.shape[-1])
            v_logs, v_ids = torch.topk(log_probs, k=expand_k, dim=-1)

            eos_logs = log_probs[:, eos_id] if eos_id is not None else None
            new_cache = outputs.past_key_values
            num_new_layers = get_num_cache_layers(new_cache)

            if eos_logs is not None:
                eos_ok = (eos_logs > log_epsilon) & (batch_char_lens >= min_len)
                if eos_ok.any():
                    eos_idx = torch.nonzero(eos_ok, as_tuple=False).squeeze(1)
                    for j in eos_idx.tolist():
                        final_candidates.append(
                            {
                                "sequence": batch_sequences[j].tolist(),
                                "score": (batch_scores[j] + eos_logs[j]).item(),
                                "finished": True,
                            }
                        )

            candidate_log_scores = batch_scores.unsqueeze(1) + v_logs
            candidate_char_lens = batch_char_lens.unsqueeze(1) + token_char_lens[v_ids]
            valid_mask = candidate_char_lens <= max_len
            if eos_id is not None:
                valid_mask = valid_mask & (v_ids != eos_id)

            candidate_log_scores = candidate_log_scores.masked_fill(~valid_mask, float("-inf"))

            cont_log_scores_batches.append(candidate_log_scores)
            cont_token_ids_batches.append(v_ids)
            cont_char_lens_batches.append(candidate_char_lens)

            if next_pwd_cache_batches is None:
                next_pwd_cache_batches = [[] for _ in range(num_new_layers)]

            for l_idx in range(num_new_layers):
                k_l, v_l = get_cache_layer(new_cache, l_idx)
                next_pwd_cache_batches[l_idx].append(
                    (k_l[:, :, info_len:, :].clone(), v_l[:, :, info_len:, :].clone())
                )

            del expanded_cache, outputs, logits, log_probs, new_cache

        if not cont_log_scores_batches or (stop_check is not None and stop_check()):
            break

        cont_log_scores = torch.cat(cont_log_scores_batches, dim=0)
        cont_token_ids = torch.cat(cont_token_ids_batches, dim=0)
        cont_char_lens = torch.cat(cont_char_lens_batches, dim=0)

        next_w = get_scheduled_beam_width(depth_idx + 1, depth, beam_width_schedule)
        flat_scores = cont_log_scores.reshape(-1)
        valid_flat = torch.isfinite(flat_scores)
        if not valid_flat.any():
            break

        next_w = min(next_w, int(valid_flat.sum().item()))
        top_scores, flat_idx = torch.topk(flat_scores, k=next_w, dim=0)

        expand_k = cont_log_scores.shape[1]
        parent_idx = flat_idx // expand_k
        choice_idx = flat_idx % expand_k

        next_tokens = cont_token_ids[parent_idx, choice_idx]
        beam_sequences = torch.cat(
            [active_sequences.index_select(0, parent_idx), next_tokens.unsqueeze(1)], dim=1
        )
        beam_scores = top_scores
        beam_char_lens = cont_char_lens[parent_idx, choice_idx]

        new_beam_pwd_cache = []
        for layer_parts in next_pwd_cache_batches:
            k_full = torch.cat([kv[0] for kv in layer_parts], dim=0)
            v_full = torch.cat([kv[1] for kv in layer_parts], dim=0)
            new_beam_pwd_cache.append(
                (k_full.index_select(0, parent_idx), v_full.index_select(0, parent_idx))
            )
            del k_full, v_full
        beam_pwd_cache = new_beam_pwd_cache
        del active_pwd_cache, next_pwd_cache_batches, cont_log_scores_batches, cont_token_ids_batches, cont_char_lens_batches

    del shared_kv_cache, beam_pwd_cache

    if not final_candidates and beam_sequences.shape[0] > 0:
        final_candidates = [
            {"sequence": beam_sequences[i].tolist(), "score": beam_scores[i].item()}
            for i in range(beam_sequences.shape[0])
        ]

    if not final_candidates:
        return []

    scores = torch.tensor([c["score"] for c in final_candidates], dtype=torch.float32, device=model.device) - score_penalty
    sequences = [c["sequence"] for c in final_candidates]
    passwords_decoded = tokenizer.batch_decode(sequences, skip_special_tokens=True)

    results = []
    for i, password_str in enumerate(passwords_decoded):
        if min_len <= len(password_str) <= max_len:
            results.append(
                {
                    "password": password_str,
                    "score": scores[i].item(),
                }
            )

    results.sort(key=lambda x: x["score"], reverse=True)
    return results


def _hf_beam_search_generate(
    model,
    tokenizer,
    auxiliary_info_ids: torch.Tensor,
    depth: int,
    beam_width_schedule: List[int],
    score_penalty: float,
    min_len: int,
    max_len: int,
):
    model_vocab_size = model.config.vocab_size
    alphanumeric_mask = get_alphanumeric_mask(tokenizer, model_vocab_size, model.device)
    token_char_lens = get_token_char_lengths(tokenizer, model_vocab_size, model.device)

    num_beams = max(1, max(beam_width_schedule) if beam_width_schedule else 10)
    eos_id = tokenizer.eos_token_id
    prompt_len = auxiliary_info_ids.shape[-1]

    processors = LogitsProcessorList(
        [
            AlphanumericMaskProcessor(alphanumeric_mask),
            MinCharLengthEosBlocker(eos_id, token_char_lens, min_len, prompt_len=prompt_len),
        ]
    )

    with torch.no_grad():
        generated = model.generate(
            input_ids=auxiliary_info_ids,
            max_new_tokens=depth,
            num_beams=num_beams,
            num_return_sequences=num_beams,
            do_sample=False,
            logits_processor=processors,
            eos_token_id=eos_id,
            pad_token_id=tokenizer.eos_token_id,
            return_dict_in_generate=True,
            output_scores=False,
        )

    seqs = generated.sequences
    generated_only = seqs[:, prompt_len:]

    if generated.sequences_scores is not None:
        seq_scores = generated.sequences_scores - score_penalty
    else:
        seq_scores = torch.zeros((generated_only.shape[0],), dtype=torch.float32, device=model.device) - score_penalty

    decoded = tokenizer.batch_decode(generated_only, skip_special_tokens=True)

    results = []
    for i, password_str in enumerate(decoded):
        if min_len <= len(password_str) <= max_len:
            results.append(
                {
                    "password": password_str,
                    "score": seq_scores[i].item(),
                }
            )

    results.sort(key=lambda x: x["score"], reverse=True)
    return results
