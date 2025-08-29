import cv2
import mediapipe as mp
import numpy as np
import math, time, random

# Mediapipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
cap = cv2.VideoCapture(0)

GRAVITY = 1.2
RESTITUTION = 0.6
FRICTION = 0.98

fireballs = []
particles = []  # particle list

def dist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    pointer = None
    snap, fist = False, False

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in handLms.landmark]b

            # skeleton hand
            conn = [(0,1),(1,2),(2,3),(3,4),
                    (0,5),(5,6),(6,7),(7,8),
                    (0,9),(9,10),(10,11),(11,12),
                    (0,13),(13,14),(14,15),(15,16),
                    (0,17),(17,18),(18,19),(19,20)]
            for a,b in conn:
                cv2.line(canvas, pts[a], pts[b], (0,200,255), 2)
            for p in pts:
                cv2.circle(canvas, p, 5, (255,0,255), -1)

            pointer = pts[8]  # index finger tip

            # SNAP (thumb + middle close)
            if dist(pts[4], pts[12]) < 40:
                snap = True

            # FIST (all fingertips near palm)
            palm = pts[0]
            if all(dist(palm, pts[i]) < 80 for i in [4,8,12,16,20]):
                fist = True
            break

    # === Gesture Actions ===
    if snap and pointer:
        if not any(fb["inHand"] for fb in fireballs):
            fireballs.append({
                "pos": [pointer[0], pointer[1]],
                "vel": [0,0],
                "r": 30,
                "inHand": True
            })

    if fist:
        fireballs = [fb for fb in fireballs if not fb["inHand"]]

    # === Update Fireballs ===
    for fb in fireballs:
        if fb["inHand"] and pointer:
            fb["pos"] = [pointer[0], pointer[1]]
            fb["vel"] = [0,0]
        else:
            fb["inHand"] = False
            fb["vel"][1] += GRAVITY
            fb["vel"][0] *= FRICTION
            fb["vel"][1] *= FRICTION
            fb["pos"][0] += fb["vel"][0]
            fb["pos"][1] += fb["vel"][1]

            # bounce
            if fb["pos"][0] < fb["r"] or fb["pos"][0] > w - fb["r"]:
                fb["vel"][0] = -fb["vel"][0]*RESTITUTION
            if fb["pos"][1] > h - fb["r"]:
                fb["pos"][1] = h - fb["r"]
                fb["vel"][1] = -fb["vel"][1]*RESTITUTION

        # --- Spawn particles for trail ---
        for _ in range(5):
            particles.append({
                "pos": [fb["pos"][0], fb["pos"][1]],
                "vel": [random.uniform(-2,2), random.uniform(-2,2)],
                "life": random.randint(8,15),
                "color": (0, random.randint(150,255), random.randint(200,255))
            })

    # === Update Particles ===
    new_particles = []
    for p in particles:
        p["pos"][0] += p["vel"][0]
        p["pos"][1] += p["vel"][1]
        p["life"] -= 1
        if p["life"] > 0:
            new_particles.append(p)
            # draw with fading alpha effect
            alpha = int(255 * (p["life"]/15))
            cv2.circle(canvas, (int(p["pos"][0]), int(p["pos"][1])), 4, p["color"], -1)
    particles = new_particles

    # === Draw Fireballs ===
    for fb in fireballs:
        x,y = int(fb["pos"][0]), int(fb["pos"][1])
        r = fb["r"]
        cv2.circle(canvas, (x,y), r, (0,128,255), -1)    # outer orange
        cv2.circle(canvas, (x,y), r-10, (0,255,255), -1) # yellow inner
        cv2.circle(canvas, (x,y), r-20, (255,255,255), -1) # white core

    cv2.imshow("🔥 Fireball Simulation", canvas)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
