"""Prepare the face swap models in models/ (about 450 MB when done).

    .venv\\Scripts\\python scripts\\get_swap_models.py [folder]

`folder` may hold copies you already have, such as LocalFaceSwap's models
folder; files not found there are downloaded (about 850 MB).

The InsightFace models are licensed for non-commercial research use only.
"""

from __future__ import annotations

import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from facefx.models import FACE_EMBEDDER, MODELS_DIR, SWAP_EMAP, SWAP_MODEL  # noqa: E402

SOURCE_MODEL = "inswapper_128.onnx"
SOURCE_URL = "https://huggingface.co/hacksider/deep-live-cam/resolve/main/inswapper_128.onnx"
EMBEDDER_ZIP_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"


def download(url: str, path: Path) -> Path:
    print(f"Downloading {url} ...")
    tmp = path.with_suffix(path.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(path)
    return path


def find(name: str, folder: Path | None) -> Path | None:
    if (MODELS_DIR / name).exists():
        return MODELS_DIR / name
    return next(iter(sorted(folder.rglob(name))), None) if folder else None


def convert(source: Path) -> None:
    """Store the model at half precision, except for its normalization math.

    Convolutions at half precision run about 1.7 times faster on Intel
    graphics. The sums of squares in the normalization layers overflow at half
    precision and give a smeared face, so everything else stays at 32 bits.
    """
    import onnx
    from onnx import numpy_helper
    from onnxconverter_common import float16

    print("Converting the swap model ...")
    model = onnx.load(str(source))
    emap = numpy_helper.to_array(model.graph.initializer[-1])
    if emap.shape != (512, 512):
        raise ValueError(f"{source} is not the inswapper_128 model")
    keep = ["ReduceMean", "Sqrt", "Mul", "Div", "Sub", "Add"]
    mixed = float16.convert_float_to_float16(model, keep_io_types=True,
                                             op_block_list=[*float16.DEFAULT_OP_BLOCK_LIST, *keep])
    tmp = MODELS_DIR / (SWAP_MODEL + ".part")
    onnx.save(mixed, str(tmp))
    np.save(MODELS_DIR / SWAP_EMAP, emap)
    tmp.replace(MODELS_DIR / SWAP_MODEL)


def main() -> int:
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if not (MODELS_DIR / FACE_EMBEDDER).exists():
        found = find(FACE_EMBEDDER, folder)
        if found:
            shutil.copy2(found, MODELS_DIR / FACE_EMBEDDER)
        else:
            archive = download(EMBEDDER_ZIP_URL, MODELS_DIR / "buffalo_l.zip")
            with zipfile.ZipFile(archive) as z:
                member = next(n for n in z.namelist() if n.endswith(FACE_EMBEDDER))
                (MODELS_DIR / FACE_EMBEDDER).write_bytes(z.read(member))
            archive.unlink()

    if not ((MODELS_DIR / SWAP_MODEL).exists() and (MODELS_DIR / SWAP_EMAP).exists()):
        convert(find(SOURCE_MODEL, folder) or download(SOURCE_URL, MODELS_DIR / SOURCE_MODEL))

    print(f"Face swap models are ready in {MODELS_DIR}")
    if (MODELS_DIR / SOURCE_MODEL).exists():
        print(f"{SOURCE_MODEL} in that folder is no longer needed and can be deleted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
