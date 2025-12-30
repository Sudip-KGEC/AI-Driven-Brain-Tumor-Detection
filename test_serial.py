import serial
import time

ser = serial.Serial('COM7', 9600)
time.sleep(5)   # allow Nano to reset

print("Tumor → LED ON")
ser.write(b'1')
time.sleep(3)

print("No tumor → LED OFF")
ser.write(b'0')

ser.close()
