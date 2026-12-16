
import serial
import struct











ser = serial.Serial()
ser.port = '/dev/ttyUSB0'
ser.baudrate = 115200
ser.timeout = 30
ser.rtscts = False
ser.dsrdtr = False
ser.dtr = False
ser.rts = False
ser.open()

count = 0

try:
    while True:
        linha = ser.readline()

        if b"Enviando" in linha:
            print("Recebendo imagem...")

            # Recebe o tamanho da imagem
            tamanho_bytes = ser.read(4)

            if len(tamanho_bytes) != 4:
                print("Erro ao receber tamanho!")
                continue

            tamanho = struct.unpack('<I', tamanho_bytes)[0]

            print(f"Tamanho: {tamanho} bytes")

            # Recebe exatamente o tamanho informado
            imagem = ser.read(tamanho)

            if len(imagem) != tamanho:
                print("Imagem incompleta!")
                continue

            # Salva o JPEG
            with open(f"imagens/imagem{count}.jpg", "wb") as f:
                count = count + 1
                f.write(imagem)

            # Aguarda confirmação de transmissão
            linha = ser.readline()

            if b"Enviado" in linha:
                print("Imagem recebida com sucesso!")

except KeyboardInterrupt:
    print("Encerrando...")

finally:
    ser.close()
