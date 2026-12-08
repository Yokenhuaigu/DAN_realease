import pytest
import torch


def test_required_cuda_rejects_missing_gpu(monkeypatch):
    from utils.gpu_runtime import require_cuda

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA.*不可用"):
        require_cuda()


def test_missing_demo_weights_show_manual_install_when_download_unconfigured(tmp_path, monkeypatch):
    from utils import demo_assets

    monkeypatch.setattr(demo_assets, "DEMO_ARCHIVE_SHA256", "")
    missing = tmp_path / "weights" / "demo" / "test.pth"
    with pytest.raises(RuntimeError, match="demo_weights.zip"):
        demo_assets.ensure_demo_weights((missing,))
