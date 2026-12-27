"""Локальный вывод TalkNet-ASD для одного непрерывного трека лица.

Адаптация https://github.com/TaoRuijie/TalkNet-ASD (model/, loss.py).
Visual frontend основан на https://github.com/lordmartian/deep_avsr.

MIT License

Copyright (c) 2021 Tao Ruijie

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import hashlib
from collections.abc import Callable
from importlib import import_module
from io import BytesIO
from pathlib import Path
from threading import Event
from typing import Any

import numpy as np
from numpy.typing import NDArray

from backend import models
from backend.models.comparison import COMPARISON_BUNDLES

type Faces = NDArray[np.uint8]
type Audio = NDArray[np.int16]
type Floats = NDArray[np.float32]


def _check(stop: Event) -> None:
    if stop.is_set():
        raise InterruptedError("Поиск говорящего лица остановлен.")


# @requirement REQ-FACT-012
def _mfcc(audio: Audio) -> Floats:
    """python_speech_features.mfcc: PCM16, 25 мс, шаг 10 мс, 13 коэффициентов."""
    signal = audio.astype(np.float64)
    signal[1:] -= 0.97 * signal[:-1]
    # В demo последний неполный видеокадр отбрасывается. Здесь нужно ровно
    # четыре окна на кадр: дополняем справа после предыскажения, не сдвигая звук.
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(signal, (0, 240)), 400)
    power = np.abs(np.fft.rfft(frames[::160], n=512)) ** 2 / 512
    mel = np.linspace(0, np.log10(1 + 8000 / 700), 28)
    bins = np.floor(513 * 700 * (10**mel - 1) / 16000)
    left, centre, right = np.lib.stride_tricks.sliding_window_view(bins, 3).T
    k = np.arange(257)[:, None]
    filters = np.maximum(
        0, np.minimum((k - left) / (centre - left), (right - k) / (right - centre))
    )
    eps = np.finfo(np.float64).eps
    banks = power @ filters
    indices = np.arange(13)
    dct = np.cos(np.pi / 26 * (np.arange(26)[:, None] + 0.5) * indices)
    features = np.log(np.where(banks == 0, eps, banks)) @ dct / np.sqrt(13)
    features *= 1 + 11 * np.sin(np.pi * indices / 22)
    energy = power.sum(axis=1)
    features[:, 0] = np.log(np.where(energy == 0, eps, energy))
    return np.asarray(features, dtype=np.float32)


def _network(torch: Any) -> Any:
    """Имена и вложенность модулей совпадают с state_dict pretrain_TalkSet."""
    nn = torch.nn

    def conv(inputs: int, outputs: int, stride: int = 1) -> Any:
        return nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False)

    class VisualBlock(nn.Module):  # type: ignore[misc,name-defined]
        def __init__(self, inputs: int, outputs: int, stride: int) -> None:
            super().__init__()
            self.conv1a = conv(inputs, outputs, stride)
            self.bn1a = nn.BatchNorm2d(outputs, eps=0.001)
            self.conv2a = conv(outputs, outputs)
            self.downsample = nn.Conv2d(inputs, outputs, 1, stride, bias=False)
            self.outbna = nn.BatchNorm2d(outputs, eps=0.001)
            self.conv1b = conv(outputs, outputs)
            self.bn1b = nn.BatchNorm2d(outputs, eps=0.001)
            self.conv2b = conv(outputs, outputs)
            self.outbnb = nn.BatchNorm2d(outputs, eps=0.001)
            self.stride = stride

        def forward(self, x: Any) -> Any:
            skip = x if self.stride == 1 else self.downsample(x)
            mid = skip + self.conv2a(self.bn1a(self.conv1a(x)).relu())
            y = self.outbna(mid).relu()
            return self.outbnb(
                mid + self.conv2b(self.bn1b(self.conv1b(y)).relu())
            ).relu()

    class GlobalNorm(nn.Module):  # type: ignore[misc,name-defined]
        def __init__(self) -> None:
            super().__init__()
            self.gamma = nn.Parameter(torch.ones(1, 512, 1))
            self.beta = nn.Parameter(torch.zeros(1, 512, 1))

        def forward(self, x: Any) -> Any:
            centred = x - x.mean(1, keepdim=True).mean(2, keepdim=True)
            var = centred.square().mean(1, keepdim=True).mean(2, keepdim=True)
            return self.gamma * centred / (var + 1e-8).sqrt() + self.beta

    class TemporalBlock(nn.Module):  # type: ignore[misc,name-defined]
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.ReLU(),
                nn.BatchNorm1d(512),
                nn.Conv1d(512, 512, 3, padding=1, groups=512, bias=False),
                nn.PReLU(),
                GlobalNorm(),
                nn.Conv1d(512, 512, 1, bias=False),
            )

        def forward(self, x: Any) -> Any:
            return x + self.net(x)

    class AudioBlock(nn.Module):  # type: ignore[misc,name-defined]
        def __init__(self, inputs: int, outputs: int, stride: int) -> None:
            super().__init__()
            self.conv1 = conv(inputs, outputs, stride)
            self.bn1 = nn.BatchNorm2d(outputs)
            self.conv2 = conv(outputs, outputs)
            self.bn2 = nn.BatchNorm2d(outputs)
            self.se = nn.Module()
            self.se.fc = nn.Sequential(
                nn.Linear(outputs, outputs // 8),
                nn.ReLU(),
                nn.Linear(outputs // 8, outputs),
                nn.Sigmoid(),
            )
            if inputs != outputs:
                self.downsample = nn.Sequential(
                    nn.Conv2d(inputs, outputs, 1, stride, bias=False),
                    nn.BatchNorm2d(outputs),
                )
            else:
                self.downsample = nn.Identity()

        def forward(self, x: Any) -> Any:
            y = self.bn1(self.conv1(x).relu())
            y = self.bn2(self.conv2(y))
            scale = self.se.fc(y.mean((2, 3)))
            return (self.downsample(x) + y * scale[:, :, None, None]).relu()

    class Attention(nn.TransformerEncoderLayer):  # type: ignore[misc,name-defined]
        def __init__(self, width: int) -> None:
            super().__init__(width, 8, width * 4)

        def forward(self, source: Any, target: Any) -> Any:
            # В TalkNet запрос приходит от второго канала, остаток — от первого.
            attended = self.self_attn(target, source, source)[0]
            x = self.norm1(source + attended)
            return self.norm2(x + self.linear2(self.linear1(x).relu()))

    net = nn.Module()
    net.model = model = nn.Module()
    model.visualFrontend = front = nn.Module()
    front.frontend3D = nn.Sequential(
        nn.Conv3d(1, 64, (5, 7, 7), (1, 2, 2), (2, 3, 3), bias=False),
        nn.BatchNorm3d(64, eps=0.001),
        nn.ReLU(),
        nn.MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1)),
    )
    front.resnet = nn.Sequential()
    for i, width in enumerate((64, 128, 256, 512), 1):
        stride = 1 if i == 1 else 2
        front.resnet.add_module(
            f"layer{i}", VisualBlock(width // stride, width, stride)
        )
    front.resnet.add_module("avgpool", nn.AvgPool2d(4))
    model.visualTCN = nn.Module()
    model.visualTCN.net = nn.Sequential(*(TemporalBlock() for _ in range(5)))
    model.visualConv1D = nn.Module()
    model.visualConv1D.net = nn.Sequential(
        nn.Conv1d(512, 256, 5, padding=2),
        nn.BatchNorm1d(256),
        nn.ReLU(),
        nn.Conv1d(256, 128, 1),
    )
    model.audioEncoder = encoder = nn.Sequential()
    encoder.add_module("conv1", nn.Conv2d(1, 16, 7, (2, 1), 3, bias=False))
    encoder.add_module("bn1", nn.BatchNorm2d(16))
    encoder.add_module("relu", nn.ReLU())
    inputs = 16
    for i, count in enumerate((3, 4, 6, 3), 1):
        width = 8 * 2**i
        blocks = [AudioBlock(inputs, width, 2 if i in (2, 3) else 1)]
        blocks.extend(AudioBlock(width, width, 1) for _ in range(count - 1))
        encoder.add_module(f"layer{i}", nn.Sequential(*blocks))
        inputs = width
    model.crossA2V = Attention(128)
    model.crossV2A = Attention(128)
    model.selfAV = Attention(256)
    for name in ("lossAV", "lossA", "lossV"):
        head = nn.Module()
        head.FC = nn.Linear(256 if name == "lossAV" else 128, 2)
        net.add_module(name, head)
    return net


def _predict(
    torch: Any, net: Any, faces: Faces, features: Floats, stop: Event
) -> Floats:
    model = net.model
    with torch.inference_mode():
        x = torch.from_numpy(features.T[None, None])
        audio = model.audioEncoder(x).mean(2).transpose(1, 2)
        _check(stop)
        x = torch.from_numpy(faces.astype(np.float32))[None, None]
        front = model.visualFrontend
        x = front.frontend3D((x / 255 - 0.4161) / 0.1688)
        x = front.resnet(x[0].transpose(0, 1)).flatten(1)
        _check(stop)
        x = model.visualTCN.net(x.T[None])
        video = model.visualConv1D.net(x).transpose(1, 2)
        # MultiheadAttention без пакетной оси: [кадры, признаки].
        av = model.crossA2V(audio[0], video[0])
        va = model.crossV2A(video[0], audio[0])
        joint = torch.cat((av, va), dim=1)
        logits = net.lossAV.FC(model.selfAV(joint, joint))
        return np.asarray(logits[:, 1].numpy(), dtype=np.float32)


def _checkpoint(path: Path, stop: Event) -> BytesIO:
    # Путь могли подменить после verified_comparison_path. Десериализуем
    # только проверенные байты, не открывая файл по имени в torch.load.
    (weights,) = COMPARISON_BUNDLES["talknet"].files
    try:
        with path.open("rb") as stream:
            data = stream.read(weights.size_bytes + 1)
    except OSError as exc:
        raise models.Damaged("Не удалось прочитать веса TalkNet.") from exc
    _check(stop)
    if len(data) != weights.size_bytes:
        raise models.Damaged("Неверный размер файла TalkNet.")
    if hashlib.sha256(data).hexdigest() != weights.sha256:
        raise models.Damaged("Не совпадает SHA-256 файла TalkNet.")
    _check(stop)
    return BytesIO(data)


# @requirement REQ-FACT-012
def scorer(stop: Event) -> Callable[[Faces, Audio], Floats]:
    """25 к/с, моно PCM16 16 кГц → логит класса «говорит» для каждого кадра."""
    _check(stop)
    path = models.verified_comparison_path("talknet", stop)
    _check(stop)
    try:
        torch = import_module("torch")
    except (ImportError, OSError) as exc:
        raise ValueError("Для TalkNet нужны зависимости speech.") from exc
    _check(stop)
    with _checkpoint(path, stop) as checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    _check(stop)
    with torch.device("meta"):
        net = _network(torch)
    net.load_state_dict(state, strict=True, assign=True)
    net.eval()
    _check(stop)

    def score(faces: Faces, audio: Audio) -> Floats:
        _check(stop)
        if (
            faces.dtype != np.uint8
            or faces.shape[1:] != (112, 112)
            or not len(faces)
            or audio.dtype != np.int16
            or audio.shape != (len(faces) * 640,)
        ):
            raise ValueError("TalkNet ожидает N кадров 112×112 и N×640 отсчётов PCM16.")
        features = _mfcc(audio)
        result = np.empty(len(faces), dtype=np.float32)
        # Верхняя граница окна из demoTalkNet — шесть секунд.
        for start in range(0, len(faces), 150):
            _check(stop)
            end = min(start + 150, len(faces))
            scores = _predict(
                torch, net, faces[start:end], features[4 * start : 4 * end], stop
            )
            _check(stop)
            if scores.shape != (end - start,) or not np.isfinite(scores).all():
                raise ValueError("Некорректные оценки TalkNet.")
            result[start:end] = scores
        return result

    return score
