import sys
sys.path.insert(0, "../libs/python_packages")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
import cv2 as cv
import os
from pathlib import Path


from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

from tensorflow.keras.applications import MobileNetV3Small
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout


# ============================================================
# 0. CONFIGURAÇÕES GLOBAIS
# ============================================================

# LabelEncoder ordena as classes alfabeticamente.
# Portanto, a ordem de saída é Apple, Banana, Orange.
target_classes = ["Apple", "Banana", "Orange"]
num_classes = len(target_classes)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Dispositivo PyTorch: {device}")


# Diretório onde está o arquivo
BASE_DIR = Path(__file__).resolve().parent

# Diretório dos pesos
WEIGHTS_DIR = BASE_DIR / "Fruit_Recognition_Weights" / "Fruit_Recognition_Weights"
# Arquivos
mobilenet_weights = WEIGHTS_DIR / "mobilenet_clahe_weights.weights.h5"
squeezenet_weights = WEIGHTS_DIR / "squeezenet_clahe_weights.pth"


# Pipeline de transformação PyTorch
transform_pipeline = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# 1. CARREGAR IMAGEM
# ============================================================

file_path = input("Digite o caminho da imagem: ").strip()

if not os.path.isfile(file_path):
    raise FileNotFoundError(
        f"Imagem não encontrada: {file_path}"
    )

print(f"\nImagem carregada: {file_path}")

img_bgr = cv.imread(file_path)

if img_bgr is None:
    raise ValueError("Não foi possível ler a imagem.")


# ============================================================
# 2. PRÉ-PROCESSAMENTO CLAHE
# ============================================================

img_rgb = cv.cvtColor(img_bgr, cv.COLOR_BGR2RGB)

lab = cv.cvtColor(img_bgr, cv.COLOR_BGR2LAB)

l, a, b = cv.split(lab)

clahe = cv.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

cl = clahe.apply(l)

img_clahe_rgb = cv.cvtColor(
    cv.merge((cl, a, b)),
    cv.COLOR_LAB2RGB
)

img_clahe_resized = cv.resize(
    img_clahe_rgb,
    (224, 224)
)


# Exibir imagem pré-processada
plt.figure(figsize=(6, 6))
plt.imshow(img_clahe_resized)
plt.title("Imagem Pré-processada (CLAHE + 224x224)")
plt.axis("off")
plt.show()


# ============================================================
# 3. RECONSTRUIR MOBILENETV3 (TENSORFLOW)
# ============================================================

print("\nCarregando MobileNetV3-Small...")

base_mobilenet = MobileNetV3Small(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_mobilenet.trainable = False

x = base_mobilenet.output

x = GlobalAveragePooling2D()(x)

x = Dropout(0.2)(x)

mobilenet_output = Dense(
    num_classes,
    activation="softmax"
)(x)

mobilenet_model = Model(
    inputs=base_mobilenet.input,
    outputs=mobilenet_output
)


# Carregar pesos treinados
mobilenet_model.load_weights(str(mobilenet_weights))


# ============================================================
# 4. RECONSTRUIR SQUEEZENET (PYTORCH)
# ============================================================

print("\nCarregando SqueezeNet 1.1...")

squeezenet_pytorch = models.squeezenet1_1(
    weights=None
)

in_channels = (
    squeezenet_pytorch.classifier[1].in_channels
)

squeezenet_pytorch.classifier[1] = nn.Conv2d(
    in_channels,
    num_classes,
    kernel_size=1,
    stride=1
)

squeezenet_pytorch = squeezenet_pytorch.to(device)


# Carregar pesos treinados

checkpoint = torch.load(
    squeezenet_weights,
    map_location=device
)

# Permite também carregar checkpoints que
# armazenam os pesos dentro de "state_dict".
if "state_dict" in checkpoint:
    checkpoint = checkpoint["state_dict"]

squeezenet_pytorch.load_state_dict(checkpoint)



# ============================================================
# 5. INFERÊNCIA - MOBILENETV3 (TENSORFLOW)
# ============================================================

print("\nExecutando inferência...")

img_tf_batch = np.expand_dims(
    img_clahe_resized.astype(np.float32),
    axis=0
)

preds_tf = mobilenet_model.predict(
    img_tf_batch,
    verbose=0
)[0]

tf_class_idx = np.argmax(preds_tf)

tf_predicted_class = target_classes[tf_class_idx]

tf_confidence = preds_tf[tf_class_idx]


# ============================================================
# 6. INFERÊNCIA - SQUEEZENET (PYTORCH)
# ============================================================

img_pil = Image.fromarray(img_clahe_rgb)

img_pt_tensor = (
    transform_pipeline(img_pil)
    .unsqueeze(0)
    .to(device)
)

squeezenet_pytorch.eval()

with torch.no_grad():

    outputs_pt = squeezenet_pytorch(img_pt_tensor)

    probs_pt = F.softmax(
        outputs_pt,
        dim=1
    ).cpu().numpy()[0]

    pt_class_idx = np.argmax(probs_pt)

    pt_predicted_class = target_classes[pt_class_idx]

    pt_confidence = probs_pt[pt_class_idx]


# ============================================================
# 7. EXIBIR RESULTADOS
# ============================================================

print("\n================ MODEL PREDICTIONS ================")

print(f"Uploaded File: {file_path}")

print("---------------------------------------------------")

print(
    f"MobileNetV3-Small (TensorFlow): "
    f"{tf_predicted_class} ({tf_confidence * 100:.2f}%)"
)

print(
    f"SqueezeNet 1.1 (PyTorch):       "
    f"{pt_predicted_class} ({pt_confidence * 100:.2f}%)"
)

print("===================================================")
