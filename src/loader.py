import os
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.model import LoRALayer
from src.config import Config
from src.vocab_constraints import warm_vocab_constraint_cache


def _resolve_hardware():
    """
    Automatically detects the installed PyTorch accelerator and selects optimal inference settings:
    - NVIDIA CUDA: SM >= 8.0 -> BF16 + TF32; SM < 8.0 (T4/RTX 20xx) -> FP16.
      Auto-enables 4-bit quantization when free VRAM < 10 GB (e.g. <= 8 GB cards).
    - AMD ROCm (Linux/WSL): BF16 if supported (RDNA3+/CDNA), else FP16; 4-bit disabled.
    - Apple Silicon (MPS): FP16.
    - Windows AMD/Intel (DirectML, if torch_directml is installed): FP16.
    - Fallback: CPU FP32.

    Returns: (target_dtype, device_map, map_location, use_4bit, backend, dml_device)
    """
    if torch.cuda.is_available():
        is_rocm = torch.version.hip is not None
        gpu_index = int(getattr(Config, "SINGLE_GPU_INDEX", 0))

        if is_rocm:
            target_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            use_4bit = False
            backend = "rocm"
        else:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            major, _ = torch.cuda.get_device_capability(gpu_index)
            target_dtype = torch.bfloat16 if major >= 8 else torch.float16

            use_4bit = bool(getattr(Config, "USE_4BIT", False))
            if not use_4bit:
                try:
                    free_vram_gb = torch.cuda.mem_get_info(gpu_index)[0] / (1024 ** 3)
                    if free_vram_gb < 10.0:
                        use_4bit = True
                        print(f"[+] Auto-enabled 4-bit quantization ({free_vram_gb:.1f} GB free VRAM < 10 GB)")
                except Exception:
                    pass
            backend = "cuda"

        if getattr(Config, "USE_SINGLE_GPU_MAP", True):
            device_map = {"": gpu_index}
            map_location = f"cuda:{gpu_index}"
        else:
            device_map = "auto"
            map_location = "cuda"

        return target_dtype, device_map, map_location, use_4bit, backend, None

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.float16, {"": "mps"}, "mps", False, "mps", None

    try:
        import torch_directml
        return torch.float16, None, "cpu", False, "dml", torch_directml.device()
    except ImportError:
        pass

    return torch.float32, {"": "cpu"}, "cpu", False, "cpu", None


def _load_pretrained_with_offline_fastpath(model_source: str, load_kwargs: dict, strict_offline: bool):
    """
    Attempts zero-network local cache loading first to avoid Hugging Face HTTP metadata checks,
    falling back to Hub download only when not yet cached and strict_offline is False.
    """
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_source,
            local_files_only=True,
            **load_kwargs,
        )
        tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=True)
        return model, tokenizer
    except OSError:
        if strict_offline:
            raise
        print(f"[+] Local cache miss for {model_source}. Downloading from Hugging Face Hub...")
        model = AutoModelForCausalLM.from_pretrained(
            model_source,
            local_files_only=False,
            **load_kwargs,
        )
        tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=False)
        return model, tokenizer


def build_model(hw=None):
    os.environ["HF_ENABLE_PARALLEL_LOADING"] = (
        "1" if bool(getattr(Config, "HF_ENABLE_PARALLEL_LOADING", True)) else "0"
    )
    os.environ["HF_PARALLEL_LOADING_WORKERS"] = str(
        getattr(Config, "HF_PARALLEL_LOADING_WORKERS", 8)
    )

    target_dtype, device_map, _, use_4bit, backend, dml_device = hw or _resolve_hardware()

    quantization_config = None
    if use_4bit and backend == "cuda":
        from transformers import BitsAndBytesConfig

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=target_dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

    local_dir = Path(getattr(Config, "LOCAL_BASE_MODEL_DIR", Config.MODELS_DIR / "base_model"))
    strict_offline = bool(getattr(Config, "USE_LOCAL_MODEL_ONLY", False))

    if (local_dir / "config.json").exists():
        model_source = str(local_dir)
        strict_offline = True
    else:
        model_source = Config.BASE_MODEL_ID

    print(
        f"[+] Loading Base Model: {model_source} "
        f"(backend={backend}, dtype={target_dtype}, 4bit={use_4bit}, sdpa=True)..."
    )

    load_kwargs = {
        "device_map": device_map,
        "dtype": target_dtype,
        "quantization_config": quantization_config,
        "attn_implementation": "sdpa",
        "low_cpu_mem_usage": True,
    }

    model, tokenizer = _load_pretrained_with_offline_fastpath(
        model_source=model_source,
        load_kwargs=load_kwargs,
        strict_offline=strict_offline,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if backend == "dml" and dml_device is not None:
        print("[+] Moving model to DirectML (Windows AMD/Intel GPU)...")
        model.to(dml_device)

    return model, tokenizer


def inject_lora_layers(model):
    """
    Lean LoRA injection loop placed directly onto each target layer's device and dtype.
    """
    target_modules = set(Config.LORA_TARGET_MODULES)

    for name, module in model.named_modules():
        module_suffix = name.split(".")[-1]
        if module_suffix in target_modules:
            parent_name, child_name = name.rsplit(".", 1)
            parent_module = model.get_submodule(parent_name)

            lora_layer = LoRALayer(
                original_layer=module,
                rank=Config.LORA_R,
                alpha=Config.LORA_ALPHA,
            )
            setattr(parent_module, child_name, lora_layer)

    return model


def _merge_lora_layers(model):
    """
    Mathematically folds LoRA weights into the base Linear weights once at load time:
    W_merged = W_base + (A @ B)^T * scaling
    Eliminates 252+ extra LoRA matmul/add kernel launches on every single forward pass.
    """
    merged_count = 0
    with torch.no_grad():
        for name, module in list(model.named_modules()):
            if isinstance(module, LoRALayer):
                orig = module.original_layer
                if hasattr(orig, "weight") and orig.weight.is_floating_point():
                    delta = (module.lora_a.float() @ module.lora_b.float()).t() * module.scaling
                    orig.weight.data.add_(delta.to(device=orig.weight.device, dtype=orig.weight.dtype))
                    parent_name, child_name = name.rsplit(".", 1)
                    setattr(model.get_submodule(parent_name), child_name, orig)
                    merged_count += 1
    if merged_count > 0:
        print(f"[+] Merged {merged_count} LoRA layers into base weights for zero-overhead inference.")
    return model


def load_full_system(weights_path=None):
    """
    Loads base model, injects LoRA adapters, loads LoRA weights directly onto target device,
    merges LoRA into base weights (when not 4-bit), switches to eval mode, and warms the vocab cache.
    """
    hw = _resolve_hardware()
    target_dtype, _, map_location, use_4bit, _, _ = hw
    resolved_weights = Path(weights_path) if weights_path else Path(Config.WEIGHTS_FILE)

    if not resolved_weights.exists():
        raise FileNotFoundError(f"LoRA weights file not found at: {resolved_weights}")

    model, tokenizer = build_model(hw=hw)
    model = inject_lora_layers(model)

    print(f"[+] Loading LoRA Weights from: {resolved_weights}...")
    checkpoint = torch.load(resolved_weights, map_location=map_location, weights_only=True)
    if isinstance(checkpoint, dict) and "lora_state_dict" in checkpoint:
        checkpoint = checkpoint["lora_state_dict"]

    model.load_state_dict(checkpoint, strict=False)

    if not use_4bit:
        model = _merge_lora_layers(model)
    else:
        for mod in model.modules():
            if isinstance(mod, LoRALayer):
                mod.lora_a.data = mod.lora_a.data.to(device=mod.original_layer.weight.device, dtype=target_dtype)
                mod.lora_b.data = mod.lora_b.data.to(device=mod.original_layer.weight.device, dtype=target_dtype)

    model.eval()
    warm_vocab_constraint_cache(tokenizer, model.config.vocab_size, model.device)
    return model, tokenizer
