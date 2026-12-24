from dataclasses import dataclass

from backend.contracts import ModelVersion, Weights
from backend.models.face_catalog import FaceBundle
from backend.models.speech_catalog import SpeechBundle


@dataclass(frozen=True)
class Bundle:
    model: ModelVersion
    language: Weights
    mmproj: Weights

    @property
    def files(self) -> tuple[Weights, Weights]:
        return self.language, self.mmproj

    def url(self, file: Weights) -> str:
        return (
            f"https://huggingface.co/{self.model.bundle_id}"
            f"/resolve/{self.model.revision}/{file.filename}"
        )

    @property
    def size_bytes(self) -> int:
        return self.language.size_bytes + self.mmproj.size_bytes


type InstallBundle = Bundle | SpeechBundle | FaceBundle


# Обе пары проверены в S06 с b13604.
CANDIDATES = (
    Bundle(
        ModelVersion(
            "Qwen/Qwen3-VL-4B-Instruct-GGUF", "1cd86afb9a95c410a6038ab3b40d8b578c892266"
        ),
        Weights(
            "Qwen3VL-4B-Instruct-Q8_0.gguf",
            4280406144,
            "054721f478bc5fa6beffb7f38eae575d45298f88cbb8d2f83ef675a727863eb1",
        ),
        Weights(
            "mmproj-Qwen3VL-4B-Instruct-F16.gguf",
            836180256,
            "256f3a43bd4205ffef48d6b92715e1e70b5b0e9aef06522584967513a9985331",
        ),
    ),
    Bundle(
        ModelVersion(
            "Qwen/Qwen3-VL-8B-Instruct-GGUF", "f982a07559d4a2f6c8744d840bf6fccab30eea96"
        ),
        Weights(
            "Qwen3VL-8B-Instruct-Q4_K_M.gguf",
            5027784800,
            "67d1659bfe71b89d50b45a4ad1a9e5b997e5bb16ce5da66a6a6167abd569e9e2",
        ),
        Weights(
            "mmproj-Qwen3VL-8B-Instruct-F16.gguf",
            1159029824,
            "ca524100ebf825c9a870db1c580d03879e0da0ab2541697e2458e64891cf9d38",
        ),
    ),
)

QWEN_4B, QWEN_8B = CANDIDATES
