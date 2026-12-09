import cv2, numpy as np, mediapipe as mp, csv, sys

label = sys.argv[1] if len(sys.argv) > 1 else None  #e.g. python collect.py clone
hands = mp.solutions.hands.Hands(max_num_hands=2, min_detection_confidence=0.6)

def features(res):
    # 2 hands x 21 pts x 3, wrist-centered and scale-normalized, zero-padded
    out = np.zeros((2, 21, 3), dtype=np.float32)
    if not res.multi_hand_landmarks:
        return None
    # sort by wrist x so hand order is stable
    hs = sorted(res.multi_hand_landmarks, key=lambda h: h.landmark[0].x)
    for i, h in enumerate(hs[:2]):
        p = np.array([[l.x, l.y, l.z] for l in h.landmark])
        p -= p[0]                      # wrist at origin
        p /= (np.abs(p).max() + 1e-6)  # scale invariance
        out[i] = p
    return out.flatten()

if __name__ == "__main__":
    cap = cv2.VideoCapture(0)
    rec = False
    with open("data.csv", "a", newline="") as f:
        w = csv.writer(f)
        while True:
            ok, frame = cap.read()
            frame = cv2.flip(frame, 1)
            res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            x = features(res)
            if rec and x is not None:
                w.writerow([label, *x])
            cv2.putText(frame, f"{label} REC={rec} (space=toggle, q=quit)",
                        (10, 30), 0, 0.7, (0, 255, 0), 2)
            cv2.imshow("collect", frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord(" "): rec = not rec
            if k == ord("q"): break