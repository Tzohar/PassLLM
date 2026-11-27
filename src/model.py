import torch
import torch.nn as nn


class LoRALayer(nn.Module):
    """
    Inference-optimized LoRA adapter layer:
    W_new(x) = W_old(x) + ((x @ A) @ B) * (alpha / rank)
    """

    def __init__(self, original_layer: nn.Module, rank: int = 16, alpha: int = 28):
        super().__init__()
        self.original_layer = original_layer
        self.original_layer.weight.requires_grad = False
        if getattr(self.original_layer, "bias", None) is not None:
            self.original_layer.bias.requires_grad = False

        d_in = original_layer.in_features
        d_out = original_layer.out_features

        param_dtype = (
            original_layer.weight.dtype
            if original_layer.weight.is_floating_point()
            else torch.float16
        )

        self.lora_a = nn.Parameter(
            torch.zeros(d_in, rank, dtype=param_dtype, device=original_layer.weight.device),
            requires_grad=False,
        )
        self.lora_b = nn.Parameter(
            torch.zeros(rank, d_out, dtype=param_dtype, device=original_layer.weight.device),
            requires_grad=False,
        )
        self.scaling = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_output = self.original_layer(x)
        x_lora = x if x.dtype == self.lora_a.dtype else x.to(self.lora_a.dtype)
        low_rank_output = (x_lora @ self.lora_a) @ self.lora_b
        if low_rank_output.dtype != original_output.dtype:
            low_rank_output = low_rank_output.to(original_output.dtype)
        return original_output + (low_rank_output * self.scaling)
