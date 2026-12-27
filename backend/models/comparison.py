"""Отдельные комплекты для сравнения лиц и голосов, не для расшифровки."""

from backend.contracts import ModelVersion, Weights
from backend.models.speech_catalog import SpeechBundle

# @requirement REQ-CAST-001
MOBILEFACENET = SpeechBundle(
    ModelVersion(
        "sangwan001/findly-mobilefacenet", "bf90e70d097084b45d8fd8337bec3c9d2d9ae2e7"
    ),
    "MobileFaceNet (сравнение лиц)",
    (
        Weights(
            "mobilefacenet.onnx",
            4319820,
            "de7150c674bf0102a5dd35967beec8c69b784051fed4de0ff0b685354dbd5b52",
        ),
    ),
)

# @requirement REQ-FACT-006
WESPEAKER = SpeechBundle(
    ModelVersion(
        "Wespeaker/wespeaker-voxceleb-resnet34-LM",
        "f0c48c298fd835726c27956a5d617bad7115627e",
    ),
    "WeSpeaker ResNet34-LM (сравнение голосов)",
    (
        Weights(
            "voxceleb_resnet34_LM.onnx",
            26530309,
            "7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068",
        ),
    ),
)

COMPARISON_BUNDLES = {"mobilefacenet": MOBILEFACENET, "wespeaker": WESPEAKER}
