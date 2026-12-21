import time
from collections import deque
import cv2
import numpy as np
from ultralytics import YOLO
from db import IdentityDB
WINDOW = "Identity Tracker"
TRAIL_LENGTH = 40 #
HEAT_SCALE = 8
HEAT_FADE = 0.997 #
model = YOLO("yolov8n.pt")
state = {"click": None, "naming_uid": None, "text": "", "show_trails": True, "show_heat": True}
trails = {}
heat = {"grid": None}

def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        state["click"] = (x,y)
        
def track_frame(frame):
    """Return a list of tracked objects for one frame."""
    result = model.track(frame, persist=True, conf=0.4, imgsz=320, verbose=False)[0]
    objects = []
    if result.boxes.id is None:
        return objects
    for box, tid, cls, conf in zip(
        result.boxes.xyxy.tolist(),
        result.boxes.id.int().tolist(),
        result.boxes.cls.int().tolist(),
        result.boxes.conf.tolist(),
    ):
        objects.append({
            "id": tid,
            "label": model.names[cls],
            "conf": conf,
            "box": tuple(map(int, box)),
        })
    return objects

def update_heat(frame, objects):
    """Warm up the spots where objects are right now, and cool everything a little."""
    h, w = frame.shape[:2]
    if heat["grid"] is None:
        heat["grid"] = np.zeros((h // HEAT_SCALE, w // HEAT_SCALE), np.float32)
    heat["grid"] *= HEAT_FADE
    glow = np.zeros_like(heat["grid"])
    for o in objects:
        if o["uid"] is None:
            continue
        x1, y1, x2, y2 = o["box"]
        centre = ((x1 + y1) // 2 // HEAT_SCALE, (y1 + y2) // 2 // HEAT_SCALE)
        radius = max(2, (x2 - x1) // 10 // HEAT_SCALE)
        cv2.circle(glow, centre, radius, 0.1, -1)
    heat["grid"] += glow
    
def draw_heat(frame):
    grid = heat["grid"]
    if grid is None:
        return
    smooth = cv2.GaussianBlur(grid, (0, 0), 2)
    peak = max(smooth.max(), 2.0)       # stops a quick pass turning bright red
    level = (np.clip(smooth / peak, 0, 1) * 255).astype(np.uint8)
    colours = cv2.applyColorMap(level, cv2.COLORMAP_INFERNO)   # black > purple > orange > yellow
    h, w = frame.shape[:2]
    colours = cv2.resize(colours, (w, h), interpolation=cv2.INTER_LINEAR)
    cv2.addWeighted(frame, 1.0, colours, 0.7, 0, dst=frame) 

def trail_color(uid):
    """Give each object its own colour, always the same one for the same uid."""
    hue = (uid * 47) % 180
    bgr = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR) [0][0]
    return tuple(int(c) for c in bgr)

def update_trails(objects):
    """Add each object's smoothed centre to its tail, and shrink tails of missing objects."""
    seen = set()
    for o in objects:
        if o["uid"] is None:
            continue
        x1, y1, x2, y2 = o["box"]
        centre = ((x1 + x2) / 2, (y1 + y2) / 2)
        points = trails.setdefault(o["uid"], deque(maxlen=TRAIL_LENGTH))
        if points:                                   # blend with the last spot to remove jitter
            lx, ly = points[-1]
            centre = (lx * 0.6 + centre[0] * 0.4, ly * 0.6 + centre[1] * 0.4)
        points.append(centre)
        seen.add(o["uid"])
    for uid in list(trails):
        if uid not in seen:
            trails[uid].popleft()
            if not trails[uid]:
                del trails[uid]

def draw_trails(frame):
    for uid, points in trails.items():
        base = trail_color(uid)
        pts = [(int(x), int(y)) for x, y in points]
        for i in range(1, len(pts)):
            strength = i / len(pts)
            color = tuple(int(c * (0.3 + 0.7 * strength)) for c in base)
            thickness = max(1, int(1 + strength * 3))
            cv2.line(frame, pts[i - 1], pts[i], color, thickness, cv2.LINE_AA)
        if pts:
            cv2.circle(frame, pts[-1], 4, base, -1, cv2.LINE_AA)   # bright dot at the head
            
                
def draw(frame, objects):
    for o in objects:
        x1, y1, x2, y2 = o["box"]
        if o["uid"] is None:
            color, text = (200, 200, 200), f'{o["label"]} ?'
        else:
            who = f'{o["name"]} (#{o["uid"]})' if o["name"] else f'{o["label"]} #{o["uid"]}'
            if o["returning"]:
                color, text = (0, 255, 255), f"{who} again"
            else:
                color, text = (0, 255, 0), who
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, text, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
def handle_click(objects):
    """If you clicked on an object, start naming it."""
    click = state["click"]
    state["click"] = None
    if click is None or state["naming_uid"] is not None:
        return
    cx, cy = click
    hits = [o for o in objects if o["uid"] is not None
            and o["box"][0] <= cx <= o["box"][2]
            and o["box"][1] <= cy <= o["box"][3]]
    if hits:
        pick = min(hits, key=lambda o: (o["box"][2] - o["box"][0]) *
                   (o["box"][3] - o["box"][1]))
        state["naming_uid"] = pick["uid"]
        state["text"] = pick["name"] or ""

def handle_key(key, db):
    """Return True if the program should quit."""
    if state["naming_uid"] is None:
        if key == ord("t"):
            state["show_trails"] = not state["show_trails"]
        elif key == ord("h"):
            state["show_heat"] = not state["show_heat"]
        elif key == ord("c"):
            heat["grid"] = None
        return key == ord("q")
    if key in (13, 10):
        db.rename(state["naming_uid"], state["text"])
        state["naming_uid"] = None
    elif key == 27:
        state["naming_uid"] = None
    elif key in (8, 127):
        state["text"] = state["text"][:-1]
    elif 32 <= key <= 126 and len(state["text"]) < 30:
        state["text"] += chr(key)
    return False

def draw_bar(frame):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h - 35), (w, h), (0, 0, 0), -1)
    if state["naming_uid"] is not None:
        msg = f'Name for #{state["naming_uid"]}: {state["text"]}_ (Enter = save, Esc = cancel)'
        cv2.putText(frame, msg, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    else:
        cv2.putText(frame, "Click an object to name it | t = trails | h = heatmap | c = clear heat | q = quit", (10, h -12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
def main():
    db = IdentityDB()
    cap = cv2.VideoCapture(0) #
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480 )
    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    prev = time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            objects = track_frame(frame)
            objects = db.update(objects, frame)
            handle_click(objects)
            update_trails(objects)
            update_heat(frame, objects)
            if state["show_heat"]:
                draw_heat(frame)
            if state["show_trails"]:
                draw_trails(frame)
            draw(frame, objects)
            now = time.time()
            fps = 1 / max(now - prev, 1e-6)
            prev = now
            cv2.putText(frame, f"FPS {fps:.0f} | Objects {len(objects)}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            draw_bar(frame)
            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if handle_key(key, db):
                break
            
    finally:
        cap.release()
        cv2.destroyAllWindows()
        db.close()
        
if __name__ == "__main__":
    main()
        