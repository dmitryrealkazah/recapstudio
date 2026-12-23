from dataclasses import dataclass

from backend.contracts import ModelVersion, Weights


# @requirement REQ-ASR-001
@dataclass(frozen=True)
class SpeechBundle:
    model: ModelVersion
    title: str
    files: tuple[Weights, ...]

    @property
    def size_bytes(self) -> int:
        return sum(file.size_bytes for file in self.files)

    def url(self, file: Weights) -> str:
        if file not in self.files:
            raise ValueError("Файл не входит в выбранный комплект")
        return (
            f"https://huggingface.co/{self.model.bundle_id}"
            f"/resolve/{self.model.revision}/{file.filename}"
        )


# @requirement REQ-ASR-004
WHISPER = SpeechBundle(
    ModelVersion(
        "Systran/faster-whisper-large-v3", "edaa852ec7e145841d8ffdb056a99866b5f0a478"
    ),
    "Whisper large-v3 (faster-whisper)",
    (
        Weights(
            "config.json",
            2394,
            "a9306624f5ec14270a014b647e5c316b6e03a662c369758d1b90697a7b0655b9",
        ),
        Weights(
            "model.bin",
            3087284237,
            "69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1",
        ),
        Weights(
            "preprocessor_config.json",
            340,
            "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711",
        ),
        Weights(
            "tokenizer.json",
            2480617,
            "6d8cbd7cd0d8d5815e478dac67b85a26bbe77c1f5e0c6d76d1ce2abc0e5f21ca",
        ),
        Weights(
            "vocabulary.json",
            1068114,
            "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1",
        ),
    ),
)

# @requirement REQ-ASR-004
GIGAAM = SpeechBundle(
    ModelVersion("ai-sage/GigaAM-v4", "9fe3ebf50c9e0cce5eed60d546938632238b6a96"),
    "GigaAM-v4 RNNT",
    (
        Weights(
            "config.json",
            2826,
            "05bc09964ee47e29c1e926ef01d70978e3d686d102f1ca0324067bead88682ca",
        ),
        Weights(
            "e2e_tokenizer.model",
            14686,
            "f547bcb38e071694ef1ddb25d9d40c86b4ab88cd0b16ab9fd52f27dd52c48e39",
        ),
        Weights(
            "model.safetensors",
            486276070,
            "2c38690c38edbd9dfc2190f1a2dacdcfbea2a692078457fc145a6034c031840a",
        ),
        Weights(
            "modeling_gigaam.py",
            177771,
            "dc0b2b56e98c55dddcce2ec6400ea8df3958883a700c153a869577bcf4f52db8",
        ),
        Weights(
            "raw_tokenizer.model",
            15374,
            "dcbe2598d1b374065091832970593a06065d498a43fbb1787de73e180d0556bc",
        ),
        Weights(
            "vad.safetensors",
            5378188,
            "fd8dfeba717992416d7f76689977c4ae9e9cc99737c1853ed625355b9f2bf692",
        ),
        Weights(
            "vad_config.json",
            767,
            "a2668614c2e0f8385115b6676c10c4cc02eb105bec4b4982582c56838c4b1141",
        ),
    ),
)

SPEECH_BUNDLES = (WHISPER, GIGAAM)


def speech_bundle(model: ModelVersion) -> SpeechBundle:
    for bundle in SPEECH_BUNDLES:
        if bundle.model == model:
            return bundle
    raise ValueError("Неизвестный комплект распознавания речи или его ревизия")
