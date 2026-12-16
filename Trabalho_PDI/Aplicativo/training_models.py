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



#=======================
#======== PRESET =======
#=======================
BASE_DIR = Path(__file__).resolve().parent

FILE_PATH = BASE_DIR / ".." / "imagens" / "classificavel.jpg"

# Diretório dos pesos
WEIGHTS_DIR = BASE_DIR / ".." / "Fruit_Recognition_Weights"
# Arquivos
mobilenet_weights = WEIGHTS_DIR / "mobilenet_ft_weights.weights.h5"
squeezenet_weights = WEIGHTS_DIR / "squeezenet_ft_weights.pth.zip"




#==========================================
#======== CONFIGURAÇÕES DOS MODELOS =======
#==========================================
TARGET_CLASSES = sorted([
    "Orange",
    "Banana",
    "Tomatoes",
    "Pitaya",
    "Red Apple",
    "Green Apple",
])

num_classes = len(TARGET_CLASSES)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Dispositivo PyTorch: {device}")


transform_pipeline = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])




#=======================
#======== CLACHE =======
#=======================

def apply_clahe(img):
    lab = cv.cvtColor(img, cv.COLOR_BGR2LAB)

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

    

    return img_clahe_rgb



#=======================
#====== MOBILINET ======
#=======================

class Mobilenet():
    def __init__(self):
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
        self.mobile = mobilenet_model

    def inference(self, clahe=False):
        img = cv.imread(str(FILE_PATH))
        
        if clahe:
            img = apply_clahe(img)
        else:
            img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
        
        img = cv.resize(img, (224, 224))
    
        img_tf_batch = np.expand_dims(
            img.astype(np.float32),
            axis=0
        )
    
        preds_tf = self.mobile.predict(
            img_tf_batch,
            verbose=0
        )[0]

        tf_class_idx = np.argmax(preds_tf)
        tf_predict_class = TARGET_CLASSES[tf_class_idx]
        tf_cofidence = preds_tf[tf_class_idx]

        return [tf_predict_class, tf_cofidence]



#=======================
#====== SQUEEZENET =====
#=======================


class Squeezenet():
    def __init__(self):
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
        self.squeeze = squeezenet_pytorch

    def inference(self, clahe=False):
        img = cv.imread(str(FILE_PATH))
        
        if clahe:
            img = apply_clahe(img)
        else:
            img = cv.cvtColor(img, cv.COLOR_BGR2RGB)

        img_pil = Image.fromarray(img)
        
        img_pt_tensor = (
            transform_pipeline(img_pil)
            .unsqueeze(0)
            .to(device)
        )

        self.squeeze.eval()

        with torch.no_grad():
            outputs_pt = self.squeeze(img_pt_tensor)

            probs_pt = F.softmax(
                outputs_pt,
                dim=1
            ).cpu().numpy()[0]

            pt_class_idx = np.argmax(probs_pt)

            pt_predicted_class = TARGET_CLASSES[pt_class_idx]

            pt_confidence = probs_pt[pt_class_idx]

            return [pt_predicted_class, pt_confidence]
