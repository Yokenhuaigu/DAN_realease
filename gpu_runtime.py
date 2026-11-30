"""Shared NVIDIA CUDA checks for the release entry points."""


class CudaUnavailable(RuntimeError):
    """The required CUDA runtime cannot run an operation on the first GPU."""


def require_cuda():
    try:
        import torch
    except (ImportError, OSError) as error:
        raise CudaUnavailable(
            f"无法加载 PyTorch：{error}。请用项目虚拟环境安装 requirements.txt。"
        ) from error

    build = torch.version.cuda or "无"
    available = torch.cuda.is_available()
    details = f"PyTorch {torch.__version__} · CUDA 构建 {build} · torch.cuda.is_available()={available}"
    if not available:
        raise CudaUnavailable(
            f"CUDA 不可用（{details}）。请检查 NVIDIA 显卡、驱动和 cu118 版 PyTorch。"
        )
    device = torch.device("cuda:0")
    try:
        name = torch.cuda.get_device_name(device)
        if torch.ones(1, device=device).square().item() != 1:
            raise RuntimeError("CUDA 自检结果不正确。")
    except RuntimeError as error:
        raise CudaUnavailable(f"CUDA 自检失败（{details}）：{error}") from error
    print(f"{details} · {name}（{device}）", flush=True)
    return device
