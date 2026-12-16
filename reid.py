import cv2
import numpy as np

def signature(frame, box):
    x1, y1, x2, y2 = box
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    crop = frame[y1:y2, x1:x2]
    if crop.shape[0] < 10 or crop.shape[1] < 10:
        return None
    ch, cw = crop.shape[:2]
    crop = crop[int(ch * 0.15):int(ch *0.85), int(cw * 0.15):int(cw * 0.85)]
    hsv = cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 4, 4],    [0, 180, 0, 256, 0, 256]).flatten()
    total = hist.sum()
    if total == 0:
        return None
    return (hist / total).astype(np.float32)

def similarity(a, b):
    return float(np.sum(np.sqrt(a * b)))
