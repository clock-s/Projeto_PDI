import struct
from training_models import FILE_PATH


def image_isprepared(serialPort):
    tamanho_bytes = serialPort.read(4) #Tamanho de bytes que diz o tamanho da imagem
    
    if len(tamanho_bytes) != 4:
        print("Erro ao receber tamanho!")
        return False

    tamanho = struct.unpack('<I', tamanho_bytes)[0]

    print(f"Tamanho: {tamanho} bytes")

    # Recebe exatamente o tamanho informado
    imagem = serialPort.read(tamanho)
    

    if len(imagem) != tamanho:
        print("Imagem incompleta!")
        return False

    # Salva o JPEG
    with open(FILE_PATH, "wb") as f:
        f.write(imagem)

    # Aguarda confirmação de transmissão
    linha = serialPort.readline()

    if b"Enviado" in linha:
        print("Imagem recebida com sucesso!")

    return True
