import torch


def detect_torch_device() -> str:
    """Detect the best available device across CUDA, MPS, and CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def device_summary() -> str:
    device = detect_torch_device()
    if device == "cuda":
        name = torch.cuda.get_device_name(0)
        return f"Using CUDA GPU: {name}"
    if device == "mps":
        return "Using Apple Metal (MPS) GPU"
    return "Using CPU"
