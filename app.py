import argparse
import json
import sys
import time
import warnings
from tqdm import tqdm
from src.config import Config
from src.loader import load_full_system
from inference import predict_password

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def parse_arguments():
    parser = argparse.ArgumentParser(description="PassLLM High-Speed Inference CLI")
    parser.add_argument("--file", type=str, required=True, help="Path to target.jsonl file with PII")
    parser.add_argument("--weights", type=str, default=None, help="Path to LoRA .pth weights")
    parser.add_argument("--superfast", action="store_true", help="Use superfast schedule [10, 20, 30]")
    parser.add_argument("--fast", action="store_true", help="Use fast schedule [30, 50, 70]")
    parser.add_argument("--deep", action="store_true", help="Use deep schedule [100, 200, 300]")
    parser.add_argument("--superdeep", action="store_true", help="Use superdeep schedule [200, 300, 500]")
    return parser.parse_args()


def load_profile(path: str) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as f:
            profile = json.load(f)
        print(f"[+] Loaded target info from: {path}")
    except Exception as e:
        print(f"[!] Error loading JSON: {e}")
        sys.exit(1)

    if not profile:
        print("[!] Error: No target information provided.")
        sys.exit(1)
    return profile


def main():
    args = parse_arguments()
    profile = load_profile(args.file)

    t_load = time.perf_counter()
    try:
        model, tokenizer = load_full_system(weights_path=args.weights)
    except FileNotFoundError as e:
        print(f"CRITICAL ERROR: {e}")
        sys.exit(1)
    print(f"[+] System ready in {time.perf_counter() - t_load:.2f}s")

    if args.superfast:
        schedule = Config.SCHEDULE_SUPERFAST
        mode_label = "SUPERFAST"
    elif args.fast:
        schedule = Config.SCHEDULE_FAST
        mode_label = "FAST"
    elif args.deep:
        schedule = Config.SCHEDULE_DEEP
        mode_label = "DEEP"
    elif args.superdeep:
        schedule = Config.SCHEDULE_SUPERDEEP
        mode_label = "SUPERDEEP"
    else:
        schedule = Config.SCHEDULE_STANDARD
        mode_label = "STANDARD"

    print(f"[+] Mode: {mode_label} ({schedule})")
    print(f"[+] Target: {profile.get('name', 'Unknown')}")

    candidates = []
    pbar = None

    t_gen = time.perf_counter()
    try:
        for update in predict_password(
            model=model,
            tokenizer=tokenizer,
            target_profile=profile,
            depth=Config.INFERENCE_DEPTH,
            beam_schedule=schedule,
            runs=Config.INFERENCE_NUM_RUNS,
            keep_ratio=Config.INFERENCE_KEEP_RATIO,
            epsilon=Config.EPSILON_END_PROB,
            max_password_length=Config.MAX_PASSWORD_LENGTH,
            min_password_length=Config.MIN_PASSWORD_LENGTH,
        ):
            status = update.get("status")
            if status == "awake":
                pbar = tqdm(total=Config.INFERENCE_NUM_RUNS, desc="Inference runs", ncols=80)
            elif status == "progress" and pbar is not None:
                pbar.update(1)
                pbar.set_postfix(candidates=update["amount"])
            elif status == "success":
                candidates = update.get("candidates", [])
    finally:
        if pbar is not None:
            pbar.close()

    print(f"[+] Inference finished in {time.perf_counter() - t_gen:.2f}s ({len(candidates)} unique candidates)")

    print("\n--- TOP GUESSES ---")
    print(f"{'CONFIDENCE':<12} | {'PASSWORD'}")
    print("-" * 34)
    for cand in candidates[:100]:
        print(f"{cand['probability']:>6.2f}%      | {cand['password']} ({cand['score']:.4f} log)")

    safe_name = (profile.get("name") or "target").strip().replace(" ", "_") or "target"
    output_path = Config.RESULTS_DIR / f"guesses_{safe_name}.json"
    counter = 1
    while output_path.exists():
        output_path = Config.RESULTS_DIR / f"guesses_{safe_name}_{counter}.json"
        counter += 1

    output_data = [
        {
            "password": c["password"],
            "confidence": f"{c['probability']:.2f}%",
            "log_score": c["score"],
        }
        for c in candidates
    ]

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=4)

    print(f"\n[+] Saved {len(candidates)} candidates to: {output_path}")


if __name__ == "__main__":
    main()
