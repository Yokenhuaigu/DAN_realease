"""Release settings and installation for the three fixed demo checkpoints."""

from hashlib import sha256
from os import replace
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = PROJECT_ROOT / "weights" / "demo"
RESNET18_EXPLAINER = DEMO_DIR / "resnet18_explainer.pth"
DAN_EXPLAINER = DEMO_DIR / "dan_explainer.pth"
DAN_EXPRESSION = DEMO_DIR / "dan_expression.pth"
DEMO_WEIGHTS = (RESNET18_EXPLAINER, DAN_EXPLAINER, DAN_EXPRESSION)

# Set this after publishing the verified archive to the repository's Release.
DEMO_ARCHIVE_URL = "https://github.com/Yokenhuaigu/DAN_realease/releases/download/v1.0.0/demo_weights.zip"
DEMO_ARCHIVE_SHA256 = "9fc3c94ffa689818a5bf67d07cb905ea49952e2f5febecbd0b0ece54a2055161"


def ensure_demo_weights(paths=DEMO_WEIGHTS):
    missing = [path for path in paths if not path.is_file()]
    if not missing:
        return
    names = "、".join(path.name for path in missing)
    manual = f"缺少演示权重：{names}。请把 demo_weights.zip 解压到项目根目录。"
    if not DEMO_ARCHIVE_URL or not DEMO_ARCHIVE_SHA256:
        raise RuntimeError(f"{manual} 当前版本尚未配置下载地址或校验值。")
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with TemporaryDirectory(dir=DEMO_DIR) as temp:
            staging = Path(temp)
            archive = staging / "demo_weights.zip"
            print("正在下载并校验演示权重…", flush=True)
            with urlopen(DEMO_ARCHIVE_URL, timeout=60) as response, archive.open("wb") as output:
                copyfileobj(response, output)
            with archive.open("rb") as source:
                if sha256_file(source) != DEMO_ARCHIVE_SHA256:
                    raise ValueError("压缩包 SHA-256 与本项目的校验值不一致。")
            with ZipFile(archive) as bundle:
                for path in missing:
                    with bundle.open(f"weights/demo/{path.name}") as source, (staging / path.name).open("wb") as output:
                        copyfileobj(source, output)
            for path in missing:
                replace(staging / path.name, path)
    except (BadZipFile, KeyError, OSError, URLError, ValueError) as error:
        raise RuntimeError(f"{manual} 自动准备失败：{error}") from error


def sha256_file(source):
    digest = sha256()
    for chunk in iter(lambda: source.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()
