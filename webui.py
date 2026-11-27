import gc
import importlib
import json
import math
import os
import re
import sys
import threading
import time
from pathlib import Path

import gradio as gr
import torch

current_file = Path(__file__).resolve()
project_root = current_file.parent
src_path = project_root / "src"
models_dir = project_root / "models"
config_file_path = src_path / "config.py"
target_file_path = project_root / "target.jsonl"

for _p in (str(project_root), str(src_path)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

file_lock = threading.Lock()
engine_lock = threading.Lock()
stop_event = threading.Event()

try:
    from src import config as config_module
    from src.loader import load_full_system
    from src.vocab_constraints import warm_vocab_constraint_cache
    from inference import predict_password
except Exception as e:
    print(f"❌ FATAL ERROR importing inference modules: {e}")
    sys.exit(1)

FACTORY_DEFAULTS = {}
for _key in dir(config_module):
    if _key.startswith("DEFAULT_"):
        _target = _key.replace("DEFAULT_", "")
        if hasattr(config_module.Config, _target):
            FACTORY_DEFAULTS[_target] = getattr(config_module, _key)

_LOADED_ENGINE = {
    "model": None,
    "tokenizer": None,
    "weights_path": None,
    "use_4bit": None,
    "lora_r": None,
    "lora_alpha": None,
}


def write_config_to_disk(key, value):
    if not config_file_path.exists():
        return

    if isinstance(value, str):
        safe_val = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
        val_str = f'"{safe_val}"'
    elif isinstance(value, bool):
        val_str = str(value)
    elif isinstance(value, float) and math.isinf(value):
        val_str = "float('-inf')" if value < 0 else "float('inf')"
    else:
        val_str = str(value)

    with file_lock:
        temp_path = config_file_path.with_suffix(".tmp")
        try:
            with open(config_file_path, "r", encoding="utf-8") as f:
                content = f.read()

            pattern = r"^(\s*)(" + re.escape(key) + r"\s*=\s*)(.+?)(?=\s*(?:#|$))"
            new_content = re.sub(
                pattern,
                lambda m: m.group(1) + m.group(2) + val_str,
                content,
                flags=re.MULTILINE,
            )

            if new_content == content:
                return

            with open(temp_path, "w", encoding="utf-8") as f:
                f.write(new_content)
                f.flush()
                os.fsync(f.fileno())

            os.replace(str(temp_path), str(config_file_path))
        except Exception as e:
            print(f"❌ File Error during config save: {e}")
            if temp_path.exists():
                try:
                    os.remove(str(temp_path))
                except OSError:
                    pass


def update_setting(key, value):
    C = config_module.Config
    current_val = getattr(C, key, None)
    if current_val is not None:
        try:
            if isinstance(current_val, bool):
                value = value.lower() in ("true", "1", "yes", "on") if isinstance(value, str) else bool(value)
            elif isinstance(current_val, int):
                value = int(float(value))
            elif isinstance(current_val, float):
                value = float(value)
            elif isinstance(current_val, str):
                value = str(value)
        except (ValueError, TypeError):
            pass

    setattr(C, key, value)
    write_config_to_disk(key, value)


def handle_ban_toggle(key, is_banned, slider_val):
    val = float("-inf") if is_banned else float(slider_val)
    update_setting(key, val)
    return gr.update(interactive=not is_banned)


def handle_slider_change(key, is_banned, slider_val):
    if not is_banned:
        update_setting(key, float(slider_val))


def get_current_config_values():
    C = config_module.Config

    def get_val(key, default_var_name, hard_fallback):
        if hasattr(C, key):
            return getattr(C, key)
        if hasattr(config_module, default_var_name):
            return getattr(config_module, default_var_name)
        return hard_fallback

    def is_inf(val):
        return math.isinf(val) and val < 0

    def safe_val(val):
        return 0.0 if math.isinf(val) else val

    return (
        get_val("MIN_PASSWORD_LENGTH", "DEFAULT_MIN_PASSWORD_LENGTH", 8),
        get_val("MAX_PASSWORD_LENGTH", "DEFAULT_MAX_PASSWORD_LENGTH", 16),
        get_val("INFERENCE_DEPTH", "DEFAULT_INFERENCE_DEPTH", 16),
        get_val("EPSILON_END_PROB", "DEFAULT_EPSILON_END_PROB", 0.15),
        get_val("INFERENCE_BATCH_SIZE", "DEFAULT_INFERENCE_BATCH_SIZE", 128),
        get_val("INFERENCE_NUM_RUNS", "DEFAULT_INFERENCE_NUM_RUNS", 10),
        get_val("INFERENCE_KEEP_RATIO", "DEFAULT_INFERENCE_KEEP_RATIO", 0.5),
        get_val("NORMALIZE_PROBABILITIES", "DEFAULT_NORMALIZE_PROBABILITIES", False),
        get_val("USE_HF_BEAM_SEARCH", "DEFAULT_USE_HF_BEAM_SEARCH", False),
        "Standard",
        safe_val(get_val("VOCAB_BIAS_UPPER", "DEFAULT_VOCAB_BIAS_UPPER", 0.0)),
        safe_val(get_val("VOCAB_BIAS_LOWER", "DEFAULT_VOCAB_BIAS_LOWER", 0.0)),
        safe_val(get_val("VOCAB_BIAS_DIGITS", "DEFAULT_VOCAB_BIAS_DIGITS", 0.0)),
        safe_val(get_val("VOCAB_BIAS_SYMBOLS", "DEFAULT_VOCAB_BIAS_SYMBOLS", 0.0)),
        is_inf(get_val("VOCAB_BIAS_UPPER", "DEFAULT_VOCAB_BIAS_UPPER", 0.0)),
        is_inf(get_val("VOCAB_BIAS_LOWER", "DEFAULT_VOCAB_BIAS_LOWER", 0.0)),
        is_inf(get_val("VOCAB_BIAS_DIGITS", "DEFAULT_VOCAB_BIAS_DIGITS", 0.0)),
        is_inf(get_val("VOCAB_BIAS_SYMBOLS", "DEFAULT_VOCAB_BIAS_SYMBOLS", 0.0)),
        get_val("VOCAB_WHITELIST", "DEFAULT_VOCAB_WHITELIST", ""),
        get_val("VOCAB_BLACKLIST", "DEFAULT_VOCAB_BLACKLIST", ""),
        get_val("USE_4BIT", "DEFAULT_USE_4BIT", False),
        get_val("LORA_R", "DEFAULT_LORA_R", 16),
        get_val("LORA_ALPHA", "DEFAULT_LORA_ALPHA", 28),
    )


def reset_to_factory():
    for key, val in FACTORY_DEFAULTS.items():
        update_setting(key, val)
    return get_current_config_values()


def reload_config_from_disk():
    """
    Reloads config.py values from disk IN-PLACE onto the shared Config class object
    so every module (inference, generation_engine, vocab_constraints, loader) sees live updates.
    """
    try:
        ns = {"__file__": str(config_file_path)}
        with open(config_file_path, "r", encoding="utf-8") as f:
            exec(compile(f.read(), str(config_file_path), "exec"), ns)
        fresh_cls = ns.get("Config")
        if fresh_cls is not None:
            for attr in dir(fresh_cls):
                if attr.startswith("_") or callable(getattr(fresh_cls, attr)):
                    continue
                setattr(config_module.Config, attr, getattr(fresh_cls, attr))
    except Exception as e:
        print(f"❌ Error reloading config: {e}")
    return get_current_config_values()


BLANK_TEMPLATE = {
    "name": "",
    "birth_year": "",
    "birth_month": "",
    "birth_day": "",
    "username": "",
    "id": "",
    "pet_name": "",
    "email": "",
    "work_email": "",
    "address": "",
    "work_address": "",
    "phone": "",
    "country": "",
    "sister_pw": [],
}

pii_cache = None


def read_pii_file():
    global pii_cache
    if pii_cache is not None:
        return pii_cache.copy()

    if not target_file_path.exists():
        pii_cache = BLANK_TEMPLATE.copy()
        return pii_cache.copy()

    try:
        with file_lock:
            with open(target_file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                full_data = BLANK_TEMPLATE.copy()
                full_data.update(data)
                pii_cache = full_data
                return full_data.copy()
    except Exception:
        return BLANK_TEMPLATE.copy()


def save_pii_data(data):
    global pii_cache
    pii_cache = data.copy()
    temp_path = target_file_path.with_suffix(".tmp")
    try:
        with file_lock:
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(str(temp_path), str(target_file_path))
    except Exception as e:
        print(f"❌ Error saving PII: {e}")
        if temp_path.exists():
            try:
                os.remove(str(temp_path))
            except OSError:
                pass


def perform_full_reset():
    save_pii_data(BLANK_TEMPLATE)
    return [""] * 13


def update_pii_field(key, value):
    data = read_pii_file()
    if key == "sister_pw":
        if isinstance(value, str):
            new_list = [line.strip() for line in value.splitlines() if line.strip()]
        elif isinstance(value, list):
            new_list = [str(r[0]).strip() for r in value if r and len(r) > 0 and str(r[0]).strip()]
        else:
            new_list = []
        if data.get(key) != new_list:
            data[key] = new_list
            save_pii_data(data)
        return

    new_val = str(value)
    if data.get(key) != new_val:
        data[key] = new_val
        save_pii_data(data)


def fmt_month(val):
    if not val:
        return ""
    digits = "".join(filter(str.isdigit, str(val)))
    if not digits:
        return ""
    return f"{max(1, min(12, int(digits))):02d}"


def fmt_day(val):
    if not val:
        return ""
    digits = "".join(filter(str.isdigit, str(val)))
    if not digits:
        return ""
    return f"{max(1, min(31, int(digits))):02d}"


def fmt_year(val):
    if not val:
        return ""
    digits = "".join(filter(str.isdigit, str(val)))
    if not digits:
        return ""
    if len(digits) == 2:
        y = int(digits)
        digits = ("20" if y < 40 else "19") + digits
    return digits[:4]


def load_pii_to_ui():
    data = read_pii_file()
    raw_spw = data.get("sister_pw", [])
    if isinstance(raw_spw, str):
        spw_text = "\n".join(x.strip() for x in raw_spw.split(",") if x.strip())
    elif isinstance(raw_spw, list):
        spw_text = "\n".join(str(x).strip() for x in raw_spw if str(x).strip())
    else:
        spw_text = ""

    return (
        data.get("name", ""),
        data.get("id", ""),
        data.get("username", ""),
        data.get("pet_name", ""),
        data.get("email", ""),
        data.get("work_email", ""),
        data.get("phone", ""),
        data.get("address", ""),
        data.get("work_address", ""),
        data.get("birth_year", ""),
        data.get("birth_month", ""),
        data.get("birth_day", ""),
        spw_text,
    )


def scan_models():
    models_dir.mkdir(parents=True, exist_ok=True)
    valid_extensions = {".pth", ".pt", ".bin", ".safetensors"}
    options = []
    for item in models_dir.iterdir():
        if item.name.startswith(".") or item.name in {"base_model", "vocab_cache", "checkpoints"}:
            continue
        if item.is_file() and item.suffix.lower() in valid_extensions:
            options.append(item.name)
    return sorted(options) if options else ["No models found"]


def refresh_model_dropdown():
    opts = scan_models()
    return gr.update(choices=opts, value=opts[0] if opts else None)


def _resolve_weights_path(model_name):
    C = config_module.Config
    if model_name and "No models" not in model_name:
        candidate = (models_dir / model_name).resolve()
        if candidate.exists():
            return candidate
    return Path(C.WEIGHTS_FILE).resolve()


def _ensure_engine_loaded(model_name):
    C = config_module.Config
    target_weights = _resolve_weights_path(model_name)

    if not target_weights.exists():
        raise FileNotFoundError(
            f"Weights file not found at {target_weights}. Place your .pth adapter in models/."
        )

    needs_reload = (
        _LOADED_ENGINE["model"] is None
        or _LOADED_ENGINE["weights_path"] != str(target_weights)
        or _LOADED_ENGINE["use_4bit"] != bool(C.USE_4BIT)
        or _LOADED_ENGINE["lora_r"] != int(C.LORA_R)
        or _LOADED_ENGINE["lora_alpha"] != int(C.LORA_ALPHA)
    )

    if needs_reload:
        if _LOADED_ENGINE["model"] is not None:
            _LOADED_ENGINE["model"] = None
            _LOADED_ENGINE["tokenizer"] = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        model, tokenizer = load_full_system(weights_path=target_weights)
        _LOADED_ENGINE.update(
            {
                "model": model,
                "tokenizer": tokenizer,
                "weights_path": str(target_weights),
                "use_4bit": bool(C.USE_4BIT),
                "lora_r": int(C.LORA_R),
                "lora_alpha": int(C.LORA_ALPHA),
            }
        )
    else:
        warm_vocab_constraint_cache(
            _LOADED_ENGINE["tokenizer"],
            _LOADED_ENGINE["model"].config.vocab_size,
            _LOADED_ENGINE["model"].device,
        )

    return _LOADED_ENGINE["model"], _LOADED_ENGINE["tokenizer"], target_weights


def load_model_handler(model_name, progress=gr.Progress()):
    if not model_name or "No models" in model_name:
        yield "⚠️ No LoRA weights (.pth) found in `models/`."
        return

    if not engine_lock.acquire(blocking=False):
        yield "⚠️ Engine is currently busy."
        return

    try:
        progress(0.1, desc=f"Loading {model_name} into VRAM...")
        yield f"⏳ Loading `{model_name}` + `{config_module.Config.BASE_MODEL_ID}` into VRAM..."
        t0 = time.perf_counter()
        model, _, weights_path = _ensure_engine_loaded(model_name)
        elapsed = time.perf_counter() - t0
        dev_str = str(model.device)
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.memory_allocated(0) / (1024 ** 3)
            dev_str = f"{gpu_name} ({vram_gb:.2f} GB VRAM)"
        progress(1.0, desc="Model Ready")
        yield f"✅ **Warm & Ready in VRAM:** `{weights_path.name}` on **{dev_str}** *(loaded in {elapsed:.1f}s)*"
    except Exception as e:
        yield f"❌ Load Error: {e}"
    finally:
        engine_lock.release()


def _schedule_from_name(schedule_mode: str):
    C = config_module.Config
    mapping = {
        "Superfast": C.SCHEDULE_SUPERFAST,
        "Fast": C.SCHEDULE_FAST,
        "Standard": C.SCHEDULE_STANDARD,
        "Deep Search": C.SCHEDULE_DEEP,
        "Super Deep": C.SCHEDULE_SUPERDEEP,
    }
    return mapping.get(schedule_mode, C.SCHEDULE_STANDARD)


def _save_results_to_disk(profile: dict, candidates: list) -> Path:
    C = config_module.Config
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = (profile.get("name") or "target").strip().replace(" ", "_") or "target"
    output_path = C.RESULTS_DIR / f"guesses_{safe_name}.json"
    counter = 1
    while output_path.exists():
        output_path = C.RESULTS_DIR / f"guesses_{safe_name}_{counter}.json"
        counter += 1

    output_data = [
        {
            "password": c["password"],
            "confidence": f"{c.get('probability', 0.0):.2f}%",
            "log_score": c.get("score", 0.0),
        }
        for c in candidates
    ]
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)
    return output_path


def run_inference_process(schedule_mode, model_name=None, progress=gr.Progress()):
    if not engine_lock.acquire(blocking=False):
        yield "⚠️ Engine is already running a job.", [], "Busy"
        return

    stop_event.clear()
    C = config_module.Config
    log_events = []

    def fmt_logs():
        return "```json\n" + "\n".join(log_events[-200:]) + "\n```"

    try:
        profile = read_pii_file()
        has_any_pii = any(
            (bool(v) if isinstance(v, list) else bool(str(v).strip()))
            for v in profile.values()
        )
        if not has_any_pii:
            yield "⚠️ Please fill in at least one Target Profile (PII) field before generating.", [], "No PII Provided"
            return

        progress(0.0, desc="Waking up GPU engine...")
        if _LOADED_ENGINE["model"] is None:
            log_events.append(json.dumps({"status": "loading_model", "weights": model_name}))
            yield fmt_logs(), [], "Loading Model into VRAM..."

        model, tokenizer, _ = _ensure_engine_loaded(model_name)
        beam_schedule = _schedule_from_name(schedule_mode)
        t_start = time.perf_counter()

        final_candidates = []
        for update in predict_password(
            model=model,
            tokenizer=tokenizer,
            target_profile=profile,
            depth=int(C.INFERENCE_DEPTH),
            beam_schedule=beam_schedule,
            batch_size=int(C.INFERENCE_BATCH_SIZE),
            runs=int(C.INFERENCE_NUM_RUNS),
            keep_ratio=float(C.INFERENCE_KEEP_RATIO),
            epsilon=float(C.EPSILON_END_PROB),
            max_password_length=int(C.MAX_PASSWORD_LENGTH),
            min_password_length=int(C.MIN_PASSWORD_LENGTH),
            stop_check=stop_event.is_set,
        ):
            status = update.get("status")

            if status == "awake":
                log_events.append(json.dumps({"status": "awake", "schedule": schedule_mode}))
                progress(0.02, desc="⚡ Engine Warm! Running beam search...")
                yield fmt_logs(), [], "Running..."

            elif status == "progress":
                step = update["step"]
                total = update["total"]
                amount = update["amount"]
                skipped = update.get("skipped", False)

                log_events.append(
                    json.dumps(
                        {
                            "status": "progress",
                            "step": step,
                            "total": total,
                            "amount": amount,
                            "skipped_duplicate_prompt": skipped,
                        }
                    )
                )
                progress(
                    (step, total),
                    desc=f"Pass {step}/{total} • {amount} unique candidates",
                )
                preview_rows = [
                    [idx + 1, c["password"], f"{c['probability']:.2f}%"]
                    for idx, c in enumerate(update.get("preview", []))
                ]
                yield fmt_logs(), preview_rows, f"Running ({step}/{total}) • {amount} candidates"

            elif status == "stopped":
                final_candidates = update.get("candidates", [])
                rows = [
                    [idx + 1, c["password"], f"{c['probability']:.2f}%"]
                    for idx, c in enumerate(final_candidates)
                ]
                log_events.append(
                    json.dumps({"status": "stopped", "candidates_found": len(final_candidates)})
                )
                yield fmt_logs(), rows, f"Stopped ({len(final_candidates)} partial candidates)"
                return

            elif status == "success":
                final_candidates = update.get("candidates", [])
                elapsed = time.perf_counter() - t_start
                saved_path = _save_results_to_disk(profile, final_candidates)
                rows = [
                    [idx + 1, c["password"], f"{c['probability']:.2f}%"]
                    for idx, c in enumerate(final_candidates)
                ]
                log_events.append(
                    json.dumps(
                        {
                            "status": "success",
                            "total_candidates": len(final_candidates),
                            "elapsed_sec": round(elapsed, 2),
                            "saved_to": str(saved_path),
                        }
                    )
                )
                progress(1.0, desc=f"Complete! {len(final_candidates)} candidates in {elapsed:.1f}s")
                yield fmt_logs(), rows, f"Completed ({len(final_candidates)} candidates in {elapsed:.1f}s)"

    except BaseException as e:
        stop_event.set()
        if isinstance(e, GeneratorExit):
            print("\n🛑 Client disconnected! Halting GPU generation immediately.")
            raise
        yield f"❌ Error: {e}", [], "Failed"
    finally:
        stop_event.set()
        if engine_lock.locked():
            engine_lock.release()


def stop_inference():
    stop_event.set()
    return "🛑 Stopping GPU loop...", "Stopping..."


CUSTOM_CSS = """
.center-row { align-items: center !important; gap: 12px !important; }
.ban-checkbox { display: flex !important; align-items: center !important; justify-content: center !important; margin-top: 0 !important; height: 100% !important; }
h3 { margin-bottom: 0.5rem !important; }
.section-header {
    font-size: 1.15rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.5px;
    margin: 0 !important;
    padding: 0 0 4px 0 !important;
    border-bottom: 2px solid var(--border-color-primary);
    line-height: 1.2 !important;
}
.header-container, .header-container .gradio-html {
    min-height: unset !important;
    padding: 0 !important;
    margin: 0 !important;
    height: auto !important;
}
.tight-header {
    display: flex;
    align-items: center;
    gap: 8px !important;
    margin: 0 !important;
    margin-top: 2px !important;
    min-height: unset !important;
}
.tight-header .gradio-html {
    min-height: unset !important;
    padding: 0 !important;
    margin: 0 !important;
}
.pii-row { margin-bottom: 0 !important; gap: 8px !important; }
.pii-row > .form { gap: 0 !important; }
#sister_pw_grid thead { display: none !important; }
"""


def create_ui():
    C = config_module.Config
    theme = gr.themes.Default(
        primary_hue="blue",
        secondary_hue="slate",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui"],
    )

    with gr.Blocks(title="PassLLM Inference Engine") as app:
        with gr.Row(variant="panel", elem_classes="header-row"):
            with gr.Column(scale=1):
                with gr.Row():
                    model_options = scan_models()
                    model_selector = gr.Dropdown(
                        choices=model_options,
                        value=model_options[0] if model_options else None,
                        label="📚 LoRA Adapter Weights",
                        container=False,
                        scale=3,
                        interactive=True,
                    )
                    load_btn = gr.Button("⚡ Load into VRAM", variant="primary", scale=1)

        status_bar = gr.Markdown(
            value="*System Ready. Load weights into VRAM or click Generate to auto-load.*"
        )
        gr.HTML("<hr style='border-top: 1px solid #e5e7eb; margin: 10px 0;'>")

        with gr.Row():
            with gr.Column(scale=1, variant="panel"):
                with gr.Group():
                    gr.HTML(
                        "<div class='section-header'>🛠️ Configuration Actions</div>",
                        elem_classes="header-container",
                    )
                    with gr.Row(variant="compact"):
                        reload_btn = gr.Button("📂 Read from Config", size="sm", variant="secondary")
                        reset_btn = gr.Button("↺ Factory Reset", size="sm", variant="stop")

                with gr.Accordion("⚡ Generation Parameters", open=True):
                    gr.HTML("<h4>📏 Length & Depth Constraints</h4>")
                    with gr.Group():
                        with gr.Row():
                            min_len = gr.Number(
                                value=C.MIN_PASSWORD_LENGTH,
                                label="Min Chars",
                                precision=0,
                                minimum=1,
                                step=1,
                            )
                            max_len = gr.Number(
                                value=C.MAX_PASSWORD_LENGTH,
                                label="Max Chars",
                                precision=0,
                                minimum=1,
                                step=1,
                            )
                            inf_depth = gr.Number(
                                value=C.INFERENCE_DEPTH,
                                label="Token Depth",
                                precision=0,
                                minimum=1,
                                step=1,
                            )

                    gr.HTML("<h4>🧠 Vectorized Beam Search</h4>")
                    schedule_dropdown = gr.Dropdown(
                        choices=["Superfast", "Fast", "Standard", "Deep Search", "Super Deep"],
                        value="Standard",
                        label="Beam Search Schedule",
                        interactive=True,
                    )
                    epsilon = gr.Slider(
                        0.01,
                        1.0,
                        value=C.EPSILON_END_PROB,
                        step=0.01,
                        label="Stop Probability (ε)",
                        info="EOS probability threshold to emit completed passwords.",
                    )
                    batch_size = gr.Slider(
                        16,
                        512,
                        value=C.INFERENCE_BATCH_SIZE,
                        step=16,
                        label="GPU Beam Batch Size",
                        info="Parallel beams per forward pass.",
                    )

                    with gr.Row():
                        num_runs = gr.Number(
                            value=C.INFERENCE_NUM_RUNS,
                            label="Num Runs",
                            precision=0,
                            minimum=1,
                            step=1,
                            info="Random PII subset passes.",
                        )
                        keep_ratio = gr.Slider(
                            0.1,
                            1.0,
                            value=C.INFERENCE_KEEP_RATIO,
                            step=0.05,
                            label="Keep Ratio",
                            info="Fraction of PII fields kept.",
                        )

                    norm_probs = gr.Checkbox(
                        label="Normalize Probabilities (Sum to 100%)",
                        value=C.NORMALIZE_PROBABILITIES,
                    )
                    use_hf_beam = gr.Checkbox(
                        label="Use HuggingFace generate() Beam Backend",
                        value=C.USE_HF_BEAM_SEARCH,
                    )

                with gr.Accordion("🔤 Vocabulary Constraints", open=False):
                    gr.HTML(
                        "<p style='margin-bottom: 10px;'><i>Length-normalized character biases (disk-cached).</i></p>"
                    )
                    with gr.Row(elem_classes="center-row"):
                        bias_upper = gr.Slider(-10, 10, value=0.0, label="🔠 Upper Bias", scale=4)
                        chk_upper = gr.Checkbox(
                            label="🚫 Ban", value=False, scale=1, min_width=20, elem_classes="ban-checkbox"
                        )
                    with gr.Row(elem_classes="center-row"):
                        bias_lower = gr.Slider(-10, 10, value=0.0, label="🔡 Lower Bias", scale=4)
                        chk_lower = gr.Checkbox(
                            label="🚫 Ban", value=False, scale=1, min_width=20, elem_classes="ban-checkbox"
                        )
                    with gr.Row(elem_classes="center-row"):
                        bias_digits = gr.Slider(-10, 10, value=0.0, label="🔢 Digit Bias", scale=4)
                        chk_digits = gr.Checkbox(
                            label="🚫 Ban", value=False, scale=1, min_width=20, elem_classes="ban-checkbox"
                        )
                    with gr.Row(elem_classes="center-row"):
                        bias_symbols = gr.Slider(-10, 10, value=0.0, label="🔣 Symbol Bias", scale=4)
                        chk_symbols = gr.Checkbox(
                            label="🚫 Ban", value=False, scale=1, min_width=20, elem_classes="ban-checkbox"
                        )
                    with gr.Row():
                        whitelist = gr.Textbox(
                            value=C.VOCAB_WHITELIST, label="✅ Whitelist", placeholder="@!#", lines=1
                        )
                        blacklist = gr.Textbox(
                            value=C.VOCAB_BLACKLIST, label="🚫 Blacklist", placeholder="spaces/chars", lines=1
                        )

                with gr.Accordion("🚀 Engine & LoRA Settings", open=False):
                    gr.HTML(
                        "<p style='margin-bottom: 8px;'><i>CUDA + BF16/FP16 + SDPA FlashAttention are configured automatically.</i></p>"
                    )
                    use_4bit = gr.Checkbox(
                        label="4-Bit Quantization (Enable only for <=8GB VRAM GPUs)",
                        value=C.USE_4BIT,
                    )
                    with gr.Row():
                        lora_r = gr.Number(value=C.LORA_R, label="LoRA Rank (r)", precision=0)
                        lora_alpha = gr.Number(value=C.LORA_ALPHA, label="LoRA Alpha", precision=0)

            with gr.Column(scale=2):
                with gr.Group():
                    with gr.Row(elem_classes="tight-header"):
                        gr.HTML(
                            "<div class='section-header'>🎯 Target Profile (PII)</div>",
                            elem_classes="header-container",
                        )

                    with gr.Row(elem_classes="pii-row"):
                        inp_name = gr.Textbox(label="👤 Full Name", placeholder="e.g. John Doe", scale=2)
                        inp_id = gr.Textbox(label="🆔 ID Number", placeholder="e.g. 123456789", scale=1)

                    with gr.Row(elem_classes="pii-row"):
                        inp_username = gr.Textbox(label="🖥️ Username", placeholder="e.g. jdoe99", scale=1)
                        inp_pet = gr.Textbox(label="🐶 Pet Name", placeholder="e.g. Fluffy", scale=1)
                        inp_phone = gr.Textbox(label="📞 Phone", placeholder="e.g. 555-0199", scale=2)

                    with gr.Row(elem_classes="pii-row"):
                        inp_email = gr.Textbox(
                            label="📧 Personal Email", placeholder="e.g. john@home.com", scale=1
                        )
                        inp_work_email = gr.Textbox(
                            label="🏢 Work Email", placeholder="e.g. john@corp.com", scale=1
                        )

                    with gr.Row(elem_classes="pii-row"):
                        inp_home_addr = gr.Textbox(
                            label="🏠 Home Address", placeholder="Street, City, Zip...", scale=1
                        )
                        inp_work_addr = gr.Textbox(
                            label="🏢 Work Address", placeholder="Office, City, Zip...", scale=1
                        )

                    with gr.Row(elem_classes="pii-row"):
                        inp_year = gr.Textbox(label="📅 Year", placeholder="YYYY")
                        inp_month = gr.Textbox(label="📅 Month", placeholder="MM")
                        inp_day = gr.Textbox(label="📅 Day", placeholder="DD")

                    with gr.Group():
                        sister_pw_box = gr.Textbox(
                            label="🔑 Sister Passwords (Known / Previous — one per line)",
                            placeholder="soph12345\n13rockm4n\n01mamamia",
                            lines=3,
                            interactive=True,
                        )

                with gr.Row(variant="panel"):
                    pii_load_btn = gr.Button("📂 Read target.jsonl", variant="secondary", scale=1)
                    clear_btn = gr.Button("🗑️ Clear", variant="secondary", scale=1)
                    gen_btn = gr.Button("🔮 Generate", variant="primary", scale=2)
                    stop_btn = gr.Button("🛑 Stop", variant="stop", scale=1)

                gr.Markdown("### 📋 Results")
                run_status = gr.Label(value="Ready", label="Status", color="gray", show_label=False)

                output_table = gr.Dataframe(
                    headers=["Rank", "Candidate", "Confidence"],
                    datatype=["number", "str", "str"],
                    interactive=False,
                )

                with gr.Accordion("View Stream Events & Logs", open=False):
                    console_log = gr.Markdown(value="*Ready...*")

        load_btn.click(load_model_handler, inputs=[model_selector], outputs=[status_bar])

        min_len.change(lambda x: update_setting("MIN_PASSWORD_LENGTH", int(x)), inputs=[min_len])
        max_len.change(lambda x: update_setting("MAX_PASSWORD_LENGTH", int(x)), inputs=[max_len])
        inf_depth.change(lambda x: update_setting("INFERENCE_DEPTH", int(x)), inputs=[inf_depth])
        epsilon.change(lambda x: update_setting("EPSILON_END_PROB", float(x)), inputs=[epsilon])
        batch_size.change(lambda x: update_setting("INFERENCE_BATCH_SIZE", int(x)), inputs=[batch_size])
        num_runs.change(lambda x: update_setting("INFERENCE_NUM_RUNS", int(x)), inputs=[num_runs])
        keep_ratio.change(lambda x: update_setting("INFERENCE_KEEP_RATIO", float(x)), inputs=[keep_ratio])
        norm_probs.change(lambda x: update_setting("NORMALIZE_PROBABILITIES", bool(x)), inputs=[norm_probs])
        use_hf_beam.change(lambda x: update_setting("USE_HF_BEAM_SEARCH", bool(x)), inputs=[use_hf_beam])

        chk_upper.change(
            fn=lambda b, v: handle_ban_toggle("VOCAB_BIAS_UPPER", b, v),
            inputs=[chk_upper, bias_upper],
            outputs=[bias_upper],
        )
        chk_lower.change(
            fn=lambda b, v: handle_ban_toggle("VOCAB_BIAS_LOWER", b, v),
            inputs=[chk_lower, bias_lower],
            outputs=[bias_lower],
        )
        chk_digits.change(
            fn=lambda b, v: handle_ban_toggle("VOCAB_BIAS_DIGITS", b, v),
            inputs=[chk_digits, bias_digits],
            outputs=[bias_digits],
        )
        chk_symbols.change(
            fn=lambda b, v: handle_ban_toggle("VOCAB_BIAS_SYMBOLS", b, v),
            inputs=[chk_symbols, bias_symbols],
            outputs=[bias_symbols],
        )
        bias_upper.change(
            fn=lambda b, v: handle_slider_change("VOCAB_BIAS_UPPER", b, v),
            inputs=[chk_upper, bias_upper],
        )
        bias_lower.change(
            fn=lambda b, v: handle_slider_change("VOCAB_BIAS_LOWER", b, v),
            inputs=[chk_lower, bias_lower],
        )
        bias_digits.change(
            fn=lambda b, v: handle_slider_change("VOCAB_BIAS_DIGITS", b, v),
            inputs=[chk_digits, bias_digits],
        )
        bias_symbols.change(
            fn=lambda b, v: handle_slider_change("VOCAB_BIAS_SYMBOLS", b, v),
            inputs=[chk_symbols, bias_symbols],
        )

        whitelist.change(lambda x: update_setting("VOCAB_WHITELIST", str(x)), inputs=[whitelist])
        blacklist.change(lambda x: update_setting("VOCAB_BLACKLIST", str(x)), inputs=[blacklist])
        use_4bit.change(lambda x: update_setting("USE_4BIT", bool(x)), inputs=[use_4bit])
        lora_r.change(lambda x: update_setting("LORA_R", int(x)), inputs=[lora_r])
        lora_alpha.change(lambda x: update_setting("LORA_ALPHA", int(x)), inputs=[lora_alpha])

        config_outputs = [
            min_len,
            max_len,
            inf_depth,
            epsilon,
            batch_size,
            num_runs,
            keep_ratio,
            norm_probs,
            use_hf_beam,
            schedule_dropdown,
            bias_upper,
            bias_lower,
            bias_digits,
            bias_symbols,
            chk_upper,
            chk_lower,
            chk_digits,
            chk_symbols,
            whitelist,
            blacklist,
            use_4bit,
            lora_r,
            lora_alpha,
        ]

        pii_inputs = [
            inp_name,
            inp_id,
            inp_username,
            inp_pet,
            inp_email,
            inp_work_email,
            inp_phone,
            inp_home_addr,
            inp_work_addr,
            inp_year,
            inp_month,
            inp_day,
            sister_pw_box,
        ]

        app.load(fn=refresh_model_dropdown, inputs=None, outputs=[model_selector])
        app.load(fn=load_pii_to_ui, inputs=None, outputs=pii_inputs)
        app.load(fn=reload_config_from_disk, inputs=None, outputs=config_outputs)

        reset_btn.click(fn=reset_to_factory, inputs=[], outputs=config_outputs)
        reload_btn.click(fn=reload_config_from_disk, inputs=[], outputs=config_outputs)

        inp_name.change(lambda x: update_pii_field("name", x), inputs=[inp_name])
        inp_id.change(lambda x: update_pii_field("id", x), inputs=[inp_id])
        inp_username.change(lambda x: update_pii_field("username", x), inputs=[inp_username])
        inp_pet.change(lambda x: update_pii_field("pet_name", x), inputs=[inp_pet])
        inp_email.change(lambda x: update_pii_field("email", x), inputs=[inp_email])
        inp_work_email.change(lambda x: update_pii_field("work_email", x), inputs=[inp_work_email])
        inp_phone.change(lambda x: update_pii_field("phone", x), inputs=[inp_phone])
        inp_home_addr.change(lambda x: update_pii_field("address", x), inputs=[inp_home_addr])
        inp_work_addr.change(lambda x: update_pii_field("work_address", x), inputs=[inp_work_addr])
        inp_year.change(lambda x: update_pii_field("birth_year", x), inputs=[inp_year])
        inp_month.change(lambda x: update_pii_field("birth_month", x), inputs=[inp_month])
        inp_day.change(lambda x: update_pii_field("birth_day", x), inputs=[inp_day])

        sister_pw_box.change(lambda x: update_pii_field("sister_pw", x), inputs=[sister_pw_box])

        inp_month.blur(fn=fmt_month, inputs=[inp_month], outputs=[inp_month])
        inp_day.blur(fn=fmt_day, inputs=[inp_day], outputs=[inp_day])
        inp_year.blur(fn=fmt_year, inputs=[inp_year], outputs=[inp_year])

        pii_load_btn.click(fn=load_pii_to_ui, inputs=[], outputs=pii_inputs)
        clear_btn.click(fn=perform_full_reset, inputs=[], outputs=pii_inputs)

        gen_event = gen_btn.click(
            fn=run_inference_process,
            inputs=[schedule_dropdown, model_selector],
            outputs=[console_log, output_table, run_status],
        )

        stop_btn.click(
            fn=stop_inference,
            inputs=[],
            outputs=[console_log, run_status],
            cancels=[gen_event],
        )

    return app, theme


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="PassLLM Gradio WebUI")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    cli_args = parser.parse_args()

    in_colab = "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ
    app, theme = create_ui()
    app.launch(theme=theme, css=CUSTOM_CSS, share=(cli_args.share or in_colab))
