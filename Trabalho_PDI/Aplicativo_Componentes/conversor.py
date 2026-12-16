from PIL import Image
import numpy as np

img = np.fromfile("imagem.jpg", dtype="<u2").reshape((240, 320))

r = ((img >> 11) & 0x1F)
g = ((img >> 5) & 0x3F)
b = (img & 0x1F)

rgb = np.stack((r, g, b), axis=-1).astype(np.uint8)

Image.fromarray(rgb).save("imagem.png")