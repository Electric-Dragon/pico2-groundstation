"""Downloads the pretrained ONNX models for the learned matchers (modules/depth/learned.py).

  uv run python -m modules.depth.models [hitnet] [crestereo] [--force]

They come from PINTO_model_zoo (github.com/PINTO0309/PINTO_model_zoo, Apache-2.0),
which ships each network as one large archive of variants (HITNet ~440 MB, CREStereo
~330 MB). The archive is streamed and only the 240x320 model is kept, 3 MB and 22 MB.
"""
import argparse
import logging
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

from .. import config

log = logging.getLogger(__name__)

ZOO = "https://s3.ap-northeast-2.wasabisys.com/pinto-model-zoo"
## name -> (archive URL, file inside it, where it goes)
MODELS: dict[str, tuple[str, str, Path]] = {
    "hitnet": (f"{ZOO}/142_HITNET/resources.tar.gz",
               "eth3d/saved_model_240x320/model_float32.onnx", config.HITNET_MODEL),
    "crestereo": (f"{ZOO}/284_CREStereo/non_tensorrt/resources_iter2.tar.gz",
                  "crestereo_combined_iter2_240x320.onnx", config.CRESTEREO_MODEL),
}


def download(name: str, force: bool = False) -> Path:
    url, member, dest = MODELS[name]
    if dest.exists() and not force:
        log.info("%s: %s already there", name, dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    log.info("%s: streaming %s for %s (stops once found; can take a few minutes)", name, url, member)
    with urllib.request.urlopen(url, timeout=60) as resp, tarfile.open(fileobj=resp, mode="r|gz") as tar:
        for entry in tar:
            if entry.name.lstrip("./") != member:
                continue
            if not entry.isfile():
                raise RuntimeError(f"{member} in {url} is not a regular file")
            with tar.extractfile(entry) as src, open(tmp, "wb") as out:
                shutil.copyfileobj(src, out)
            tmp.replace(dest)
            log.info("%s: wrote %s (%.1f MB)", name, dest, dest.stat().st_size / 1e6)
            return dest
    raise RuntimeError(f"{member} not found in {url}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download ONNX models for --algo hitnet / crestereo.")
    parser.add_argument("names", nargs="*", metavar="NAME",
                        help=f"which models: {', '.join(MODELS)} (default: all)")
    parser.add_argument("--force", action="store_true", help="download again even if present")
    args = parser.parse_args()
    unknown = set(args.names) - set(MODELS)
    if unknown:
        parser.error(f"unknown model {', '.join(sorted(unknown))}; choose from {', '.join(MODELS)}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        for name in args.names or MODELS:
            download(name, args.force)
    except (OSError, RuntimeError, tarfile.TarError) as e:
        sys.exit(f"download failed: {e}")


if __name__ == "__main__":
    main()
