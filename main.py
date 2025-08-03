import cv2
import time
import numpy as np
import HandTrackingModule as htm
import math
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

########################################
wCam, hCam = 640, 480
########################################

cap = cv2.VideoCapture(0)
cap.set(3, wCam)
cap.set(4, hCam)

pTime = 0

detector = htm.HandDetector()


device = AudioUtilities.GetSpeakers()
interface = device.Activate(
    IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
volume = cast(interface, POINTER(IAudioEndpointVolume))
# print(f"- Muted: {bool(volume.GetMute())}")
# print(f"- Volume level: {volume.GetMasterVolumeLevel()} dB")
# print(f"- Volume range: {volume.GetVolumeRange()[0]} dB - {volume.GetVolumeRange()[1]} dB") # --> -63.5 dB - 0.0 dB (min to max)

volRange = volume.GetVolumeRange()
minVol = volRange[0]  # -63.5 dB
maxVol = volRange[1]  # 0.0 dB

volBar = 400
vol = 0
volPer = 0

while True:
    ret,img = cap.read()

    img = detector.findHands(img)

    ldmList = detector.findPosition(img, draw=False)  
    if len(ldmList) != 0:
        # print(ldmList[4], ldmList[8])  # Print thumb tip and index finger tip positions

        x1, y1 = ldmList[4][1], ldmList[4][2]  # Thumb tip coordinates
        x2, y2 = ldmList[8][1], ldmList[8][2]   # Index finger tip coordinates
        cx, cy = int((x1+x2)/2), int((y1+y2)/2)

        cv2.circle(img, (x1, y1), 15, (255, 0, 255), cv2.FILLED)  
        cv2.circle(img, (x2, y2), 15, (255, 0, 255), cv2.FILLED)
        cv2.line(img, (x1,y1), (x2,y2), (255, 0, 255), 3)
        cv2.circle(img, (cx, cy), 15, (255, 0, 255), cv2.FILLED)

        length = math.hypot(x2-x1, y2-y1) # Calculate distance between thumb and index finger tips
        # print(length)

        # hand range 50 - 300, Volume Range -63.5 to 0.0
        vol = np.interp(length, [55, 300], [minVol, maxVol])  # Map length to volume range
        print(int(length), vol)
        volume.SetMasterVolumeLevel(vol, None) # used to set value for volume

        volBar = np.interp(length, [50, 300], [400, 150])
        volPer = np.interp(length, [50, 300], [0, 100])


        if length < 55:  # gives button effect 
            cv2.circle(img, (cx, cy), 15, (0, 255, 0), cv2.FILLED)

    cv2.rectangle(img,(50, 150), (85, 400), (0, 255,0), 3)
    cv2.rectangle(img,(50, int(volBar)), (85, 400), (0, 255,0), cv2.FILLED)

    cv2.putText(img, f'{int(volPer)} %', (40, 450), cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 3)





    cTime = time.time()
    fps = 1/(cTime - pTime)
    pTime = cTime

    cv2.putText(img, f'FPS: {int(fps)}', (20, 60), cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 3)

    cv2.imshow('frame', img)
    if cv2.waitKey(1) == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()

