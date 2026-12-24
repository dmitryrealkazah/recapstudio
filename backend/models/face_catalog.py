"""Один комплект OpenCV Zoo из двух независимо версионируемых репозиториев."""

from dataclasses import dataclass
from hashlib import blake2b

from backend.contracts import ModelVersion, Weights

_YUNET = "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310"
_SFACE = "3d7082438a6e4551e840c9b2bb60b71e8da4b524"


@dataclass(frozen=True)
class FaceBundle:
    model: ModelVersion
    title: str
    files: tuple[Weights, Weights]

    @property
    def size_bytes(self) -> int:
        return sum(file.size_bytes for file in self.files)

    def url(self, file: Weights) -> str:
        if file == self.files[0]:
            repo, revision = "face_detection_yunet", _YUNET
        elif file == self.files[1]:
            repo, revision = "face_recognition_sface", _SFACE
        else:
            raise ValueError("Файл не входит в комплект распознавания лиц")
        return (
            f"https://huggingface.co/opencv/{repo}/resolve/{revision}/{file.filename}"
        )


# @requirement REQ-CAST-001
FACE = FaceBundle(
    ModelVersion(
        "opencv/YuNet-SFace",
        # Восстановление прерванных установок ожидает 40 hex-символов.
        blake2b(f"{_YUNET}:{_SFACE}".encode(), digest_size=20).hexdigest(),
    ),
    "YuNet + SFace (OpenCV Zoo)",
    (
        Weights(
            "face_detection_yunet_2023mar.onnx",
            232589,
            "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        ),
        Weights(
            "face_recognition_sface_2021dec.onnx",
            38696353,
            "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        ),
    ),
)
