"""Restore the optional Nova streaming ASR encoder from its two Git parts."""
from pathlib import Path
import hashlib
import os
import tempfile

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "sherpa-streaming-zipformer-zh-14M" / "encoder-epoch-99-avg-1.int8.onnx"
EXPECTED_SHA256 = "1c556ea57cec304e55ec4b72e52c1cc098bb01476ed7d90f3de939fe126487b1"
PARTS = [MODEL.with_name(MODEL.name + ".part01"), MODEL.with_name(MODEL.name + ".part02")]


def sha256_file(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def main() -> None:
    if MODEL.exists():
        if sha256_file(MODEL) == EXPECTED_SHA256:
            print("Encoder already present and verified:", MODEL)
            return
        raise SystemExit("An encoder file already exists but differs; move it aside before restoring.")
    missing = [str(part) for part in PARTS if not part.is_file()]
    if missing:
        raise SystemExit("Missing model parts: " + ", ".join(missing))

    digest = hashlib.sha256()
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=MODEL.parent, prefix="nova-encoder-", suffix=".tmp", delete=False) as target:
            temp_path = Path(target.name)
            for part in PARTS:
                with part.open("rb") as source:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(chunk)
                        target.write(chunk)
        if digest.hexdigest() != EXPECTED_SHA256:
            raise SystemExit("Restoration failed: encoder SHA-256 mismatch.")
        if MODEL.exists():
            raise SystemExit("Encoder appeared during restoration; leaving it unchanged.")
        os.replace(temp_path, MODEL)
        print("Restored and verified:", MODEL)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


if __name__ == "__main__":
    main()
