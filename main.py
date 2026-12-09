import cv2, numpy as np, mediapipe as mp, joblib, time
from collect import features

clf = joblib.load("sign_clf.joblib")
hands = mp.solutions.hands.Hands(max_num_hands=2, min_detection_confidence=0.6)
seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
draw = mp.solutions.drawing_utils

def shift(img, dx):
    # translate image horizontally, fill with zeros
    M = np.float32([[1, 0, dx], [0, 1, 0]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))

def smoke(frame, cx, cy, strength):
    # cheap smoke puff: blurred white blob that fades with strength (0..1)
    layer = np.zeros(frame.shape[:2], np.float32)
    cv2.circle(layer, (cx, cy), 110, strength, -1)
    layer = cv2.GaussianBlur(layer, (0, 0), 35)[..., None]
    return (frame * (1 - layer) + 255 * layer).astype(np.uint8)

cap = cv2.VideoCapture(0)
hold, clones_until, poof_t = 0, 0, 0
OFFSETS = [-420, -210, 210, 420]  # clone positions in px

while True:
    ok, frame = cap.read()
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = hands.process(rgb)

    # classify sign, require it to be held for ~10 frames
    x = features(res)
    sign = clf.predict([x])[0] if x is not None else "none"
    hold = hold + 1 if sign == "clone" else 0
    if hold == 10:
        clones_until = time.time() + 6   # clones last 6 s
        poof_t = time.time()

    if res.multi_hand_landmarks:
        for h in res.multi_hand_landmarks:
            draw.draw_landmarks(frame, h, mp.solutions.hands.HAND_CONNECTIONS)

    out = frame.copy()
    if time.time() < clones_until:
        mask = seg.process(rgb).segmentation_mask  # float 0..1
        m = (mask > 0.6).astype(np.uint8)
        for dx in OFFSETS:
            fs, ms = shift(frame, dx), shift(m, dx)
            out = np.where(ms[..., None] > 0, fs, out)
        out = np.where(m[..., None] > 0, frame, out)  # original on top

    # smoke at clone positions for 0.4 s after trigger and at expiry
    t = time.time() - poof_t
    if 0 < t < 0.4:
        h, w = out.shape[:2]
        for dx in OFFSETS:
            out = smoke(out, w // 2 + dx, h // 2, 1 - t / 0.4)

    cv2.putText(out, sign, (10, 30), 0, 0.9, (0, 255, 0), 2)
    cv2.imshow("jutsu", out)
    if cv2.waitKey(1) & 0xFF == ord("q"): break