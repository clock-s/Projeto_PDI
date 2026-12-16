import serial
import time

import training_models as tm
from see_uart import image_isprepared


ser = serial.Serial()
ser.port = '/dev/ttyUSB0'
ser.baudrate = 115200
ser.timeout = 30
ser.rtscts = False
ser.dsrdtr = False
ser.dtr = False
ser.rts = False


connected = False
result = 0

image = False

print("Configurando a MobileNet")
mob = tm.Mobilenet()

print("Configurando a SqueezeNet")
sqz = tm.Squeezenet()




#===================
#==== APLICAÇÃO ====
#===================

while True:

    if not ser.is_open:
        try:
            ser.open()
            connected = True

        except serial.SerialException as e:
            print(e)
            ##print('Camera não conectada ou com mal contato')
            time.sleep(2)
            continue



    while connected:
        try:
            linha = ser.readline()
            if not linha:
                continue

        except serial.SerialException as e:
            print(e)
            ser.close()
            connected = False


        if b"Enviando" in linha:
            print("Recebendo imagem...")

            image = image_isprepared(ser)

        if image:
            print('Imagem gerada e enviada')
            mob_result = mob.inference()
            sqz_result = sqz.inference()
    
            print(
                f"MobileNetV3-Small (TensorFlow): "
                f"{mob_result[0]} ({mob_result[1] * 100:.2f}%)"
            )


            print(
                f"SqueezeNet 1.1 (PyTorch):       "
                f"{sqz_result[0]} ({sqz_result[1] * 100:.2f}%)"
            )

            image = False
