"""app.model_loader — wraps the HW3_A bundle's predict.py.

The bundle is the unit of truth. This module:
  1. Discovers the bundle on disk (env BUNDLE_DIR or ../HW3_A/bundle).
  2. Imports the BundlePredictor class.
  3. Verifies the MANIFEST.json SHAs at startup (fail-fast on corruption).
  4. Holds one global predictor instance (lifespan-managed by main.py).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# --- Bundle discovery constants ---
# When the image is built with the bundle baked in, the structure is:
#   /app/
#     app/                    <-- this FastAPI service
#     bundle/                 <-- the bundle
#       model/                <-- model.safetensors + tokenizer files
#       predict.py            <-- BundlePredictor class
#       MANIFEST.json
#       metadata.json
#       requirements.txt

_DEFAULT_BUNDLE_IN_IMAGE = "/app/bundle"
_DEV_BUNDLE = str(
    Path(__file__).resolve().parent.parent.parent / "HW3_A" / "bundle"
)


def _resolve_bundle_dir() -> Path:
    def bundle_root(path: Path) -> Optional[Path]:
        if (path / "MANIFEST.json").exists():
            return path
        if path.name == "model" and (path.parent / "MANIFEST.json").exists():
            return path.parent
        return None

    env = os.getenv("BUNDLE_DIR", "").strip()
    if env:
        path = Path(env).expanduser().resolve()
        if path.exists():
            root = bundle_root(path)
            if root is not None:
                return root

    image_path = Path(_DEFAULT_BUNDLE_IN_IMAGE)
    root = bundle_root(image_path)
    if root is not None:
        return root

    dev_path = Path(_DEV_BUNDLE)
    root = bundle_root(dev_path)
    if root is not None:
        return root

    raise FileNotFoundError(
        f"Bundle not found. Checked {_DEFAULT_BUNDLE_IN_IMAGE} and {_DEV_BUNDLE}; "
        "set BUNDLE_DIR to the verified HW3_A bundle."
    )


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_manifest(bundle_dir: Path) -> tuple[bool, str]:
    manifest_path = bundle_dir / "MANIFEST.json"
    if not manifest_path.exists():
        return False, f"missing manifest: {manifest_path}"

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"invalid manifest JSON: {exc}"

    files = manifest.get("files", {})
    if not isinstance(files, dict) or not files:
        return False, "manifest has no files mapping"

    for rel, expected in files.items():
        if not isinstance(expected, str) or expected.startswith("REPLACE"):
            return False, f"placeholder hash for {rel}"
        path = bundle_dir / rel
        if not path.exists():
            return False, f"missing file listed in manifest: {rel}"
        actual = _sha256(path)
        if actual != expected:
            return False, f"sha mismatch for {rel}: expected {expected}, got {actual}"

    return True, f"{len(files)} files OK"


@dataclass
class LoadState:
    loaded: bool = False
    error: Optional[str] = None
    bundle_dir: Optional[Path] = None
    manifest_ok: Optional[bool] = None
    manifest_msg: Optional[str] = None


@dataclass
class ModelService:
    state: LoadState = field(default_factory=LoadState)
    predictor: Optional[object] = None
    metadata: dict = field(default_factory=dict)

    def load(self) -> None:
        self.state = LoadState()
        self.predictor = None
        self.metadata = {}

        try:
            bundle_dir = _resolve_bundle_dir()
            self.state.bundle_dir = bundle_dir
            manifest_ok, manifest_msg = _verify_manifest(bundle_dir)
            self.state.manifest_ok = manifest_ok
            self.state.manifest_msg = manifest_msg
            if not manifest_ok:
                raise RuntimeError(f"manifest verification failed: {manifest_msg}")

            model_dir = bundle_dir / "model"
            if not model_dir.exists():
                raise FileNotFoundError(f"bundle model directory not found: {model_dir}")

            os.environ["BUNDLE_DIR"] = str(model_dir)
            if str(bundle_dir) not in sys.path:
                sys.path.insert(0, str(bundle_dir))

            import predict  # type: ignore  # noqa: E402

            predict.load_bundle(str(model_dir))
            self.predictor = predict

            meta_path = bundle_dir / "metadata.json"
            if meta_path.exists():
                self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            try:
                self.metadata.update(predict.info())
            except Exception:
                pass

            self.state.loaded = True
        except Exception as exc:
            self.state.loaded = False
            self.state.error = str(exc)

    def require_predictor(self) -> object:
        if not self.state.loaded or self.predictor is None:
            raise RuntimeError(self.state.error or "model not loaded")
        return self.predictor

    def info(self) -> dict:
        return {
            "bundle_loaded": self.state.loaded,
            "bundle_dir": str(self.state.bundle_dir) if self.state.bundle_dir else "",
            "manifest_ok": self.state.manifest_ok,
            "manifest_msg": self.state.manifest_msg,
            "error": self.state.error,
            "metadata": self.metadata,
        }
