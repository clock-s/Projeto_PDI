# -*- coding: utf-8 -*-
"""
Classificador Local de Frutas — MobileNetV3-Small (TensorFlow) & SqueezeNet 1.1 (PyTorch).

Fluxo de operação:
1. Verifica se os pesos treinados já existem na mesma pasta deste arquivo.
2. Se existirem, inicializa ambos os modelos diretamente a partir desses pesos.
3. Caso contrário, verifica se o dataset 'chrisfilo/fruit-recognition' está em cache
   (baixando via kagglehub caso não esteja), executa o treinamento completo
   (Transfer Learning + Fine-Tuning) exibindo o progresso por epoch no terminal e
   salva os pesos finais na mesma pasta deste script.
4. Expõe interface para classificar uma única imagem por vez (caminho, bytes,
   stream de upload externo, PIL.Image ou array NumPy).
"""



from __future__ import annotations

from glob import glob
import io
import os
from pathlib import Path
import sys
from typing import BinaryIO, Union


sys.path.insert(0, "../libs/python_packages")


import cv2 as cv
import kagglehub
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.models as models
import torchvision.transforms as transforms

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV3Small
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model

# ==============================================================================
# Configurações de GPU e constantes globais
# ==============================================================================
for _gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(_gpu, True)

BASE_DIR = Path(__file__).resolve().parent

DATASET_HANDLE = "chrisfilo/fruit-recognition"
MOBILENET_WEIGHTS_PATH = BASE_DIR / ".." / "mobilenet_weights.weights.h5"
SQUEEZENET_WEIGHTS_PATH = BASE_DIR / ".." / "squeezenet_weights.pth"

IMG_SIZE = (224, 224)
INPUT_SHAPE = (224, 224, 3)
BATCH_SIZE = 32
SHUFFLE_BUFFER_SIZE = 1000

# Hiperparâmetros — Fase 1 (Transfer Learning) e Fase 2 (Fine-Tuning)
TL_EPOCHS = 5
TL_LEARNING_RATE = 1e-3
FT_EPOCHS = 3
FT_LEARNING_RATE = 1e-5

NUM_WORKERS = min(2, os.cpu_count() or 1)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Lista completa das classes alvo (ordem alfabética idêntica ao LabelEncoder)
TARGET_CLASSES = [
    "Orange",
    "Banana",
    "Tomatoes",
    "Pitaya",
    "Red Apple",
    "Green Apple",
]
CLASS_NAMES = sorted(TARGET_CLASSES)
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)

# Mapeamento das subpastas específicas de maçãs para os rótulos finais
APPLE_SUBFOLDER_MAP = {
    "Apple A": "Red Apple",
    "Apple B": "Red Apple",
    "Apple C": "Red Apple",
    "Apple D": "Green Apple",
    "Apple F": "Green Apple",
}

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif")

PYTORCH_TRANSFORMS = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

ImageInput = Union[str, Path, bytes, BinaryIO, Image.Image, np.ndarray]


# ==============================================================================
# Cache e carregamento do dataset via kagglehub
# ==============================================================================
def _find_cached_kagglehub_dataset(dataset_handle: str = DATASET_HANDLE) -> Path | None:
    """Verifica se o dataset já existe no diretório de cache local do kagglehub."""
    owner, slug = dataset_handle.split("/", 1)
    cache_roots: list[Path] = []

    env_cache = os.environ.get("KAGGLEHUB_CACHE")
    if env_cache:
        cache_roots.append(Path(env_cache))

    cache_roots.append(Path.home() / ".cache" / "kagglehub")
    cache_roots.append(Path("/root/.cache/kagglehub"))

    for root in dict.fromkeys(cache_roots):
        versions_dir = root / "datasets" / owner / slug / "versions"
        if not versions_dir.is_dir():
            continue

        version_dirs = sorted(
            [d for d in versions_dir.iterdir() if d.is_dir() and any(d.iterdir())],
            key=lambda p: int(p.name) if p.name.isdigit() else p.name,
            reverse=True,
        )
        if version_dirs:
            return version_dirs[0]

    return None


def resolve_dataset_path(dataset_handle: str = DATASET_HANDLE) -> Path:
    """Retorna o caminho do dataset em cache ou realiza o download via kagglehub."""
    cached_path = _find_cached_kagglehub_dataset(dataset_handle)
    if cached_path is not None:
        print(f"Dataset encontrado em cache local: {cached_path}")
        return cached_path

    print(f"Dataset '{dataset_handle}' não encontrado em cache. Iniciando download via kagglehub...")
    downloaded_path = Path(kagglehub.dataset_download(dataset_handle))
    print(f"Path to dataset files: {downloaded_path}")
    return downloaded_path


def _collect_images_by_pattern(pattern: str, label: str) -> list[dict]:
    """Busca imagens recursivamente a partir de um padrão glob e associa o rótulo."""
    return [
        {"image_path": filepath, "label": label}
        for filepath in glob(pattern, recursive=True)
        if filepath.lower().endswith(VALID_EXTENSIONS)
    ]


def load_dataset(dataset_dir: Path) -> pd.DataFrame:
    """Carrega os caminhos e rótulos das imagens do dataset."""
    dataset_root = str(dataset_dir)
    image_records: list[dict] = []
    apple_labels = set(APPLE_SUBFOLDER_MAP.values())

    # 1. Classes padrão (não-maçãs)
    for class_name in TARGET_CLASSES:
        if class_name in apple_labels:
            continue
        pattern = os.path.join(dataset_root, "**", f"*{class_name}*", "*.*")
        image_records.extend(_collect_images_by_pattern(pattern, class_name))

    # 2. Subpastas específicas de maçãs
    for apple_subfolder, apple_label in APPLE_SUBFOLDER_MAP.items():
        if apple_label not in TARGET_CLASSES:
            continue
        pattern = os.path.join(dataset_root, "**", "Apple", apple_subfolder, "*.*")
        image_records.extend(_collect_images_by_pattern(pattern, apple_label))

    df = pd.DataFrame(image_records)
    if df.empty:
        raise FileNotFoundError(
            f"Nenhuma imagem do dataset de treinamento foi encontrada em: {dataset_dir}"
        )

    df = df.drop_duplicates(subset=["image_path"]).reset_index(drop=True)
    df["label_encoded"] = df["label"].map(CLASS_TO_IDX).astype(int)
    return df


# ==============================================================================
# Pipelines de dados para treinamento (TensorFlow e PyTorch)
# ==============================================================================
def _read_and_resize_tf(img_path_tensor: tf.Tensor) -> np.ndarray:
    """Lê a imagem do disco em RGB e redimensiona para entrada do MobileNetV3."""
    decoded_path = img_path_tensor.numpy().decode("utf-8")
    try:
        with Image.open(decoded_path) as img:
            img_rgb = np.array(img.convert("RGB"))
        return cv.resize(img_rgb, IMG_SIZE).astype(np.float32)
    except Exception:
        return np.zeros(INPUT_SHAPE, dtype=np.float32)


def _load_and_preprocess_tf_image(image_path: tf.Tensor, label: tf.Tensor):
    image = tf.py_function(_read_and_resize_tf, [image_path], tf.float32)
    image.set_shape(INPUT_SHAPE)
    label_one_hot = tf.one_hot(label, depth=NUM_CLASSES)
    return image, label_one_hot


def build_tf_train_dataset(df: pd.DataFrame) -> tf.data.Dataset:
    """Constrói um tf.data.Dataset de treinamento com shuffle, paralelismo e prefetch."""
    dataset = tf.data.Dataset.from_tensor_slices(
        (df["image_path"].values, df["label_encoded"].values)
    )
    dataset = dataset.shuffle(buffer_size=SHUFFLE_BUFFER_SIZE)
    dataset = dataset.map(
        _load_and_preprocess_tf_image,
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    return dataset.batch(BATCH_SIZE).prefetch(buffer_size=tf.data.AUTOTUNE)


class FruitsDataset(Dataset):
    """Dataset customizado do PyTorch para treinamento."""

    def __init__(self, dataframe: pd.DataFrame, transform=None):
        self.image_paths = dataframe["image_path"].tolist()
        self.labels = dataframe["label_encoded"].astype(int).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        with Image.open(self.image_paths[idx]) as img:
            image = img.convert("RGB")
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label


def build_pytorch_train_loader(df: pd.DataFrame) -> DataLoader:
    """Constrói o DataLoader de treinamento do PyTorch."""
    dataset = FruitsDataset(df, transform=PYTORCH_TRANSFORMS)
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=NUM_WORKERS > 0,
    )


# ==============================================================================
# Construção das arquiteturas
# ==============================================================================
def build_mobilenet(use_imagenet_weights: bool = True) -> tuple[Model, Model]:
    """Instancia a arquitetura MobileNetV3-Small e retorna (modelo, base)."""
    base_model = MobileNetV3Small(
        input_shape=INPUT_SHAPE,
        include_top=False,
        weights="imagenet" if use_imagenet_weights else None,
    )
    base_model.trainable = False

    x = GlobalAveragePooling2D()(base_model.output)
    x = Dropout(0.2)(x)
    predictions = Dense(NUM_CLASSES, activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=predictions)
    return model, base_model


def build_squeezenet(use_imagenet_weights: bool = True) -> nn.Module:
    """Instancia a arquitetura SqueezeNet 1.1 adaptada para NUM_CLASSES."""
    weights = models.SqueezeNet1_1_Weights.DEFAULT if use_imagenet_weights else None
    model = models.squeezenet1_1(weights=weights)

    for param in model.parameters():
        param.requires_grad = False

    in_channels = model.classifier[1].in_channels
    model.classifier[1] = nn.Conv2d(
        in_channels, NUM_CLASSES, kernel_size=(1, 1), stride=(1, 1)
    )
    model.num_classes = NUM_CLASSES
    return model.to(DEVICE)


# ==============================================================================
# Rotinas de treinamento (Transfer Learning + Fine-Tuning) com log de epochs
# ==============================================================================
class _EpochProgressCallback(tf.keras.callbacks.Callback):
    """Exibe apenas a etapa e o epoch em execução no terminal, sem métricas."""

    def __init__(self, model_name: str, phase_label: str, total_epochs: int) -> None:
        super().__init__()
        self.model_name = model_name
        self.phase_label = phase_label
        self.total_epochs = total_epochs

    def on_epoch_begin(self, epoch: int, logs=None) -> None:
        print(
            f"[{self.model_name}] Treinamento em andamento — "
            f"{self.phase_label} | Epoch {epoch + 1}/{self.total_epochs}",
            flush=True,
        )


def _train_pytorch_epochs(
    model: nn.Module,
    data_loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    epochs: int,
    phase_label: str,
) -> None:
    """Executa o laço de treinamento no PyTorch exibindo o epoch atual no terminal."""
    model.train()
    for epoch in range(1, epochs + 1):
        print(
            f"[SqueezeNet 1.1] Treinamento em andamento — "
            f"{phase_label} | Epoch {epoch}/{epochs}",
            flush=True,
        )
        for images, labels in data_loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()


def train_and_save_mobilenet(
    train_df: pd.DataFrame,
    weights_path: Path = MOBILENET_WEIGHTS_PATH,
) -> Model:
    """Treina o MobileNetV3-Small (Transfer Learning + Fine-Tuning) e salva os pesos."""
    tf_train_dataset = build_tf_train_dataset(train_df)
    model, base_model = build_mobilenet(use_imagenet_weights=True)

    # Fase 1: Transfer Learning (base congelada)
    base_model.trainable = False
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=TL_LEARNING_RATE),
        loss="categorical_crossentropy",
    )
    model.fit(
        tf_train_dataset,
        epochs=TL_EPOCHS,
        shuffle=False,
        verbose=0,
        callbacks=[
            _EpochProgressCallback(
                "MobileNetV3-Small", "Fase 1/2 (Transfer Learning)", TL_EPOCHS
            )
        ],
    )

    # Fase 2: Fine-Tuning (base descongelada)
    base_model.trainable = True
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=FT_LEARNING_RATE),
        loss="categorical_crossentropy",
    )
    model.fit(
        tf_train_dataset,
        epochs=FT_EPOCHS,
        shuffle=False,
        verbose=0,
        callbacks=[
            _EpochProgressCallback(
                "MobileNetV3-Small", "Fase 2/2 (Fine-Tuning)", FT_EPOCHS
            )
        ],
    )

    model.save_weights(str(weights_path))
    return model


def train_and_save_squeezenet(
    train_df: pd.DataFrame,
    weights_path: Path = SQUEEZENET_WEIGHTS_PATH,
) -> nn.Module:
    """Treina o SqueezeNet 1.1 (Transfer Learning + Fine-Tuning) e salva os pesos."""
    train_loader = build_pytorch_train_loader(train_df)
    model = build_squeezenet(use_imagenet_weights=True)
    criterion = nn.CrossEntropyLoss()

    # Fase 1: Transfer Learning (apenas camada classificadora)
    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer_tl = optim.Adam(trainable_params, lr=TL_LEARNING_RATE)
    _train_pytorch_epochs(
        model,
        train_loader,
        optimizer_tl,
        criterion,
        TL_EPOCHS,
        "Fase 1/2 (Transfer Learning)",
    )

    # Fase 2: Fine-Tuning (todas as camadas descongeladas)
    for param in model.parameters():
        param.requires_grad = True
    optimizer_ft = optim.Adam(model.parameters(), lr=FT_LEARNING_RATE)
    _train_pytorch_epochs(
        model,
        train_loader,
        optimizer_ft,
        criterion,
        FT_EPOCHS,
        "Fase 2/2 (Fine-Tuning)",
    )

    torch.save(model.state_dict(), str(weights_path))
    model.eval()
    return model


# ==============================================================================
# Pré-processamento e inferência de imagem única (upload externo)
# ==============================================================================
def _load_pil_rgb(image_source: ImageInput) -> Image.Image:
    """Converte diferentes formatos de upload externo em uma PIL.Image RGB."""
    if isinstance(image_source, Image.Image):
        return image_source.convert("RGB")

    if isinstance(image_source, (str, Path)):
        with Image.open(image_source) as img:
            return img.convert("RGB")

    if isinstance(image_source, bytes):
        with Image.open(io.BytesIO(image_source)) as img:
            return img.convert("RGB")

    if isinstance(image_source, np.ndarray):
        return Image.fromarray(image_source).convert("RGB")

    if hasattr(image_source, "read"):
        raw_bytes = image_source.read()
        if hasattr(image_source, "seek"):
            image_source.seek(0)
        with Image.open(io.BytesIO(raw_bytes)) as img:
            return img.convert("RGB")

    raise TypeError(
        "Formato de imagem não suportado. Forneça caminho, bytes, stream de arquivo, "
        "PIL.Image ou numpy.ndarray."
    )


class FruitClassifier:
    """Gerencia inicialização/treinamento local e classificação de uma imagem por vez."""

    def __init__(self, weights_dir: str | Path = BASE_DIR) -> None:
        self.weights_dir = Path(weights_dir).resolve()
        self.mobilenet_weights_path = self.weights_dir / MOBILENET_WEIGHTS_PATH.name
        self.squeezenet_weights_path = self.weights_dir / SQUEEZENET_WEIGHTS_PATH.name

        self.mobilenet_model: Model | None = None
        self.squeezenet_model: nn.Module | None = None

        self._initialize_models()

    def _initialize_models(self) -> None:
        """Carrega os pesos existentes na pasta ou treina do zero caso estejam ausentes."""
        mobilenet_exists = self.mobilenet_weights_path.is_file()
        squeezenet_exists = self.squeezenet_weights_path.is_file()

        train_df: pd.DataFrame | None = None
        if not (mobilenet_exists and squeezenet_exists):
            print("Pesos não encontrados na pasta local. Preparando dataset para treinamento...")
            dataset_path = resolve_dataset_path(DATASET_HANDLE)
            train_df = load_dataset(dataset_path)

        # MobileNetV3-Small (TensorFlow)
        if mobilenet_exists:
            self.mobilenet_model, _ = build_mobilenet(use_imagenet_weights=False)
            self.mobilenet_model.load_weights(str(self.mobilenet_weights_path))
            print(f"MobileNetV3-Small inicializado com pesos locais: {self.mobilenet_weights_path.name}")
        else:
            print("Iniciando treinamento do MobileNetV3-Small...")
            self.mobilenet_model = train_and_save_mobilenet(
                train_df, self.mobilenet_weights_path
            )
            print(f"Treinamento concluído. Pesos salvos em: {self.mobilenet_weights_path.name}")

        # SqueezeNet 1.1 (PyTorch)
        if squeezenet_exists:
            self.squeezenet_model = build_squeezenet(use_imagenet_weights=False)
            state_dict = torch.load(
                str(self.squeezenet_weights_path),
                map_location=DEVICE,
                weights_only=True,
            )
            self.squeezenet_model.load_state_dict(state_dict)
            self.squeezenet_model.eval()
            print(f"SqueezeNet 1.1 inicializado com pesos locais: {self.squeezenet_weights_path.name}")
        else:
            print("Iniciando treinamento do SqueezeNet 1.1...")
            self.squeezenet_model = train_and_save_squeezenet(
                train_df, self.squeezenet_weights_path
            )
            print(f"Treinamento concluído. Pesos salvos em: {self.squeezenet_weights_path.name}")

    def predict(self, image_source: ImageInput) -> dict[str, dict]:
        """
        Classifica uma única imagem enviada externamente usando ambos os modelos.

        Parâmetros:
            image_source: caminho do arquivo, bytes, objeto file-like (upload),
                          PIL.Image ou np.ndarray RGB.

        Retorna:
            Dicionário com classe predita, confiança e probabilidades por classe
            para 'mobilenet' e 'squeezenet'.
        """
        pil_img = _load_pil_rgb(image_source)

        # Inferência — MobileNetV3-Small (TensorFlow)
        tf_input = cv.resize(np.array(pil_img), IMG_SIZE).astype(np.float32)
        tf_batch = np.expand_dims(tf_input, axis=0)
        tf_probs = self.mobilenet_model.predict(tf_batch, verbose=0)[0]
        tf_idx = int(np.argmax(tf_probs))

        # Inferência — SqueezeNet 1.1 (PyTorch)
        pt_tensor = PYTORCH_TRANSFORMS(pil_img).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            pt_logits = self.squeezenet_model(pt_tensor)
            pt_probs = torch.softmax(pt_logits, dim=1)[0].cpu().numpy()
        pt_idx = int(np.argmax(pt_probs))

        return {
            "mobilenet": {
                "label": CLASS_NAMES[tf_idx],
                "confidence": float(tf_probs[tf_idx]),
                "probabilities": {
                    name: float(prob) for name, prob in zip(CLASS_NAMES, tf_probs)
                },
            },
            "squeezenet": {
                "label": CLASS_NAMES[pt_idx],
                "confidence": float(pt_probs[pt_idx]),
                "probabilities": {
                    name: float(prob) for name, prob in zip(CLASS_NAMES, pt_probs)
                },
            },
        }


if __name__ == "__main__":
    classifier = FruitClassifier()

    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        result = classifier.predict(image_path)
        print(f"\nClassificação para '{image_path}':")
        print(
            f"  MobileNetV3-Small: {result['mobilenet']['label']} "
            f"({result['mobilenet']['confidence'] * 100:.2f}%)"
        )
        print(
            f"  SqueezeNet 1.1:    {result['squeezenet']['label']} "
            f"({result['squeezenet']['confidence'] * 100:.2f}%)"
        )
    else:
        print(
            "\nModelos prontos para uso. Para classificar uma imagem pelo terminal, execute:\n"
            f"  python {Path(__file__).name} caminho/da/imagem.jpg"
        )
