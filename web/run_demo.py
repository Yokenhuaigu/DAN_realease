"""Start the three-tab GPU demo from the project directory."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.gpu_runtime import require_cuda


def main():
    parser = argparse.ArgumentParser(description="启动 ResNet18、DAN 与照片识别网页")
    parser.add_argument("--port", type=int, default=17862, help="本地网页端口")
    args = parser.parse_args()

    try:
        device = require_cuda()
        from web.explainer.app import serve

        serve(device, args.port, with_expression=True)
    except (ImportError, OSError, RuntimeError) as error:
        parser.exit(1, f"启动失败：{error}\n")


if __name__ == "__main__":
    main()
