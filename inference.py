import gc
import math
import random
from typing import Callable, Dict, Optional
import torch
from src.generation_engine import dynamic_beam_search
from src.config import Config


def _score_and_sort_candidates(candidates_dict: Dict[str, dict]) -> list:
    deduped = [dict(c) for c in candidates_dict.values()]
    if not deduped:
        return []

    if getattr(Config, "NORMALIZE_PROBABILITIES", False):
        max_score = max(c.get("score", -999.0) for c in deduped)
        exp_scores = [math.exp(max(c.get("score", -999.0) - max_score, -100.0)) for c in deduped]
        total = sum(exp_scores) or 1.0
        for cand, val in zip(deduped, exp_scores):
            cand["probability"] = round(max(min((val / total) * 100.0, 99.99), 0.01), 2)
    else:
        temperature = float(getattr(Config, "TEMPERATURE", 10.0)) or 10.0
        for cand in deduped:
            score = cand.get("score", -999.0)
            if score <= -100.0:
                cand["probability"] = 0.01
            else:
                prob = math.exp(score / temperature) * 100.0
                cand["probability"] = max(min(round(prob, 2), 99.99), 0.01)

    deduped.sort(key=lambda x: (x.get("probability", 0.0), x.get("score", -999.0)), reverse=True)
    return deduped


def predict_password(
    model,
    tokenizer,
    target_profile: dict,
    depth: int = None,
    beam_schedule=None,
    batch_size: int = None,
    runs: int = None,
    keep_ratio: float = None,
    epsilon: float = None,
    max_password_length: int = None,
    min_password_length: int = None,
    stop_check: Optional[Callable[[], bool]] = None,
):
    """
    Streaming inference generator with O(1) dictionary deduplication, prompt-duplicate skipping,
    and immediate GPU halt on client disconnect or user stop.
    """
    if depth is None:
        depth = int(getattr(Config, "INFERENCE_DEPTH", 16))
    if beam_schedule is None:
        beam_schedule = Config.SCHEDULE_STANDARD
    if batch_size is None:
        batch_size = int(getattr(Config, "INFERENCE_BATCH_SIZE", 128))
    if runs is None:
        runs = int(getattr(Config, "INFERENCE_NUM_RUNS", 10))
    if keep_ratio is None:
        keep_ratio = float(getattr(Config, "INFERENCE_KEEP_RATIO", 0.5))
    if epsilon is None:
        epsilon = float(getattr(Config, "EPSILON_END_PROB", 0.15))
    if max_password_length is None:
        max_password_length = int(getattr(Config, "MAX_PASSWORD_LENGTH", 16))
    if min_password_length is None:
        min_password_length = int(getattr(Config, "MIN_PASSWORD_LENGTH", 8))

    best_candidates: Dict[str, dict] = {}
    num_runs = max(1, int(runs))
    target_keep_ratio = float(keep_ratio)
    start_ratio = (target_keep_ratio * 0.2) + 0.8
    seen_prompts = set()

    try:
        yield {"status": "awake"}

        for run_idx in range(num_runs):
            if stop_check is not None and stop_check():
                partial = _score_and_sort_candidates(best_candidates)
                yield {"status": "stopped", "candidates": partial}
                return

            progress = run_idx / max(1, num_runs - 1)
            current_keep_ratio = start_ratio + (target_keep_ratio - start_ratio) * progress

            new_profile = {
                k: list(v) if isinstance(v, list) else v
                for k, v in target_profile.items()
            }

            for main_field, variant_field, prob in Config.field_variations:
                if random.random() < prob and variant_field in new_profile and new_profile[variant_field]:
                    new_profile[main_field] = new_profile[variant_field]

            for existing_field in list(new_profile.keys()):
                if existing_field not in Config.schema_defaults:
                    del new_profile[existing_field]

            profile_partial = {}
            for key, value in new_profile.items():
                if random.random() < current_keep_ratio:
                    if isinstance(value, list):
                        filtered_items = [
                            item for item in value if random.random() < current_keep_ratio
                        ]
                        if filtered_items:
                            profile_partial[key] = filtered_items
                    elif value:
                        profile_partial[key] = value

            prompt_text = Config.get_formatted_input(profile_partial, tokenizer=tokenizer)

            if prompt_text in seen_prompts:
                yield {
                    "status": "progress",
                    "step": run_idx + 1,
                    "total": num_runs,
                    "amount": len(best_candidates),
                    "skipped": True,
                }
                continue

            seen_prompts.add(prompt_text)

            input_ids = tokenizer(prompt_text, return_tensors="pt")["input_ids"].to(model.device)
            candidates = dynamic_beam_search(
                model=model,
                tokenizer=tokenizer,
                auxiliary_info_ids=input_ids,
                depth=int(depth),
                batch_size=int(batch_size),
                epsilon=epsilon,
                beam_width_schedule=beam_schedule,
                score_penalty=progress * 0.5,
                min_password_length=min_password_length,
                max_password_length=max_password_length,
                stop_check=stop_check,
            )

            for cand in candidates:
                pw = cand.get("password")
                if isinstance(pw, str) and pw.strip():
                    current_score = cand.get("score", -999.0)
                    if pw not in best_candidates or current_score > best_candidates[pw].get("score", -999.0):
                        best_candidates[pw] = cand

            del input_ids, candidates
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if stop_check is not None and stop_check():
                partial = _score_and_sort_candidates(best_candidates)
                yield {"status": "stopped", "candidates": partial}
                return

            preview_top = _score_and_sort_candidates(best_candidates)[:100]
            yield {
                "status": "progress",
                "step": run_idx + 1,
                "total": num_runs,
                "amount": len(best_candidates),
                "skipped": False,
                "preview": preview_top,
            }

        deduped_candidates = _score_and_sort_candidates(best_candidates)
        yield {"status": "success", "candidates": deduped_candidates}

    except BaseException:
        print("\n🛑 Client disconnected or interrupted! Halting GPU loop immediately to save compute...")
        raise
