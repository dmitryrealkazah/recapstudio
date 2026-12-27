"""Настройка новых загрузок не участвует в выборе подключённой модели."""

import json
import stat
from pathlib import Path
from tempfile import NamedTemporaryFile

from backend.models.catalog import InstallBundle
from backend.models.comparison import MOBILEFACENET, TALKNET, WESPEAKER
from backend.models.face_catalog import FaceBundle
from backend.models.speech_catalog import SpeechBundle


def valid_path(value: object) -> bool:
    if not isinstance(value, str) or "\0" in value or not Path(value).is_absolute():
        return False
    try:
        value.encode()
    except UnicodeError:
        return False
    return True


# @requirement REQ-MDL-013
def save(standard: Path, root: str) -> None:
    record = standard.parent / "model-root.json"
    if not root:
        record.unlink(missing_ok=True)
        return
    record.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=record.parent, delete_on_close=False) as stream:
        stream.write(json.dumps({"root": root}).encode())
        stream.close()
        Path(stream.name).replace(record)


def configured(standard: Path) -> Path | None:
    record = standard.parent / "model-root.json"
    try:
        if stat.S_ISREG(record.lstat().st_mode):
            root = json.loads(record.read_bytes())["root"]
            if isinstance(root, str) and valid_path(root):
                return Path(root)
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        pass
    return None


# @requirement REQ-MDL-010
def parent(root: Path, bundle: InstallBundle) -> Path:
    if bundle.model in (WESPEAKER.model, TALKNET.model):
        return root / "voices"
    if isinstance(bundle, FaceBundle) or bundle.model == MOBILEFACENET.model:
        return root / "faces"
    if isinstance(bundle, SpeechBundle):
        return root / "speech"
    return root / "other"


# @requirement REQ-MDL-014
def discover(root: Path, bundle: InstallBundle, connected: Path | None) -> Path | None:
    for base in (parent(root, bundle), root):
        candidate = base / bundle.model.revision
        if candidate == connected:
            continue
        try:
            if stat.S_ISDIR(candidate.lstat().st_mode) and not candidate.is_junction():
                return candidate
        except OSError:
            continue
    return None
