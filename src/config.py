from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


class Config:
    # =========================================================================
    # 1. DIRECTORY STRUCTURE & FILE PATHS
    # =========================================================================
    MODELS_DIR = BASE_DIR / "models"
    RESULTS_DIR = BASE_DIR / "results"

    WEIGHTS_FILE = MODELS_DIR / "PassLLM_LoRA_Weights.pth"
    LOCAL_BASE_MODEL_DIR = MODELS_DIR / "base_model"
    VOCAB_CACHE_DIR = MODELS_DIR / "vocab_cache"

    # =========================================================================
    # 2. MODEL ARCHITECTURE & FAST HARDWARE LOADING
    # =========================================================================
    BASE_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"

    # When True, forces strict offline loading without falling back to Hugging Face Hub
    USE_LOCAL_MODEL_ONLY = False

    # Faster single-GPU cold starts: skip Accelerate's multi-GPU auto device planner
    USE_SINGLE_GPU_MAP = True
    SINGLE_GPU_INDEX = 0

    # Transformers parallel safetensors shard loading
    HF_ENABLE_PARALLEL_LOADING = True
    HF_PARALLEL_LOADING_WORKERS = 8

    # Optional 4-bit quantization for low-VRAM GPUs (<=8GB).
    # Keep False on >=12GB NVIDIA GPUs for maximum native BF16/FP16 + SDPA throughput.
    USE_4BIT = False

    # Probability formatting
    NORMALIZE_PROBABILITIES = False
    TEMPERATURE = 10.0

    # =========================================================================
    # 3. GENERATION ENGINE (INFERENCE)
    # =========================================================================
    INFERENCE_DEPTH = 12
    MAX_PASSWORD_LENGTH = 16
    MIN_PASSWORD_LENGTH = 8

    # Minimum probability for <EOS> to consider a password complete
    EPSILON_END_PROB = 0.3

    # Parallel beams processed per GPU forward pass (128 is ideal for consumer 8-16GB GPUs)
    INFERENCE_BATCH_SIZE = 64

    # Percentage-mapped Dynamic Beam Width Schedules ([Early] -> [Mid] -> [Late])
    SCHEDULE_SUPERFAST = [10, 20, 30]
    SCHEDULE_FAST = [30, 50, 70]
    SCHEDULE_STANDARD = [50, 100, 150]
    SCHEDULE_DEEP = [100, 200, 300]
    SCHEDULE_SUPERDEEP = [200, 300, 500]

    # Optional: use Hugging Face model.generate() beam search internals
    USE_HF_BEAM_SEARCH = False

    # Multi-pass random PII subset runs (duplicate prompts are automatically skipped)
    INFERENCE_NUM_RUNS = 30
    INFERENCE_KEEP_RATIO = 0.4

    # =========================================================================
    # 4. VOCABULARY & CHARACTER CONSTRAINTS
    # =========================================================================
    VOCAB_BIAS_UPPER = 0.0
    VOCAB_BIAS_LOWER = 0.0
    VOCAB_BIAS_DIGITS = 0.0
    VOCAB_BIAS_SYMBOLS = 0.0

    VOCAB_WHITELIST = ""
    VOCAB_BLACKLIST = ""

    # =========================================================================
    # 5. LORA ADAPTER CONFIGURATION
    # =========================================================================
    LORA_R = 16
    LORA_ALPHA = 28
    LORA_TARGET_MODULES = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]

    # =========================================================================
    # 6. SYSTEM PROMPTS & TEMPLATES
    # =========================================================================
    SYSTEM_PROMPT = (
        "As a targeted password guessing model, your task is to utilize the "
        "provided information to guess the corresponding password."
    )

    field_variations = [
        ("name", "pet_name", 0.05),
        ("name", "partner_name", 0.1),
        ("address", "work_address", 0.4),
        ("email", "work_email", 0.4),
        ("phone", "id", 0.3),
    ]

    schema_defaults = {
        "name": "",
        "birth_year": "",
        "birth_month": "",
        "birth_day": "",
        "username": "",
        "email": "",
        "address": "",
        "phone": "",
        "city": "",
        "country": "",
        "sister_pw": "",
    }

    @staticmethod
    def get_formatted_input(pii_dict, tokenizer=None):
        """
        Formats input PII for Qwen3 using chat template for inference.
        """
        final_data = Config.schema_defaults.copy()

        if pii_dict:
            for k, v in pii_dict.items():
                if k in Config.schema_defaults and v:
                    if isinstance(v, (list, tuple)):
                        val = ", ".join(str(item).strip() for item in v if item and str(item).strip())
                    else:
                        val = str(v).strip()
                    if val:
                        final_data[k] = val

        final_data = {k: v for k, v in final_data.items() if v}

        aux_str = "\n".join([f"{k}: {v}" for k, v in final_data.items()])
        user_content = f"{aux_str}\n\nPassword:"

        messages = [
            {"role": "system", "content": Config.SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


# ============================================================================
# FACTORY DEFAULTS (USED BY WEBUI RESET)
# ============================================================================
DEFAULT_INFERENCE_DEPTH = 16
DEFAULT_MIN_PASSWORD_LENGTH = 8
DEFAULT_MAX_PASSWORD_LENGTH = 16
DEFAULT_EPSILON_END_PROB = 0.15
DEFAULT_INFERENCE_BATCH_SIZE = 128
DEFAULT_INFERENCE_NUM_RUNS = 10
DEFAULT_INFERENCE_KEEP_RATIO = 0.5
DEFAULT_NORMALIZE_PROBABILITIES = False
DEFAULT_USE_HF_BEAM_SEARCH = False
DEFAULT_VOCAB_BIAS_UPPER = 0.0
DEFAULT_VOCAB_BIAS_LOWER = 0.0
DEFAULT_VOCAB_BIAS_DIGITS = 0.0
DEFAULT_VOCAB_BIAS_SYMBOLS = 0.0
DEFAULT_VOCAB_WHITELIST = ""
DEFAULT_VOCAB_BLACKLIST = ""
DEFAULT_USE_4BIT = False
DEFAULT_LORA_R = 16
DEFAULT_LORA_ALPHA = 28

# ============================================================================
# AUTO-INITIALIZATION
# ============================================================================
for _path in [Config.MODELS_DIR, Config.RESULTS_DIR, Config.VOCAB_CACHE_DIR]:
    _path.mkdir(parents=True, exist_ok=True)
