# python demo2.py            -> webcam
# python demo2.py clip.mp4   -> video file
# Keys: C = calibrate neutral face, R = reset, Esc = quit
# Needs: face_landmarker.task and pose_landmarker_lite.task in the same folder
import sys, time, cv2, numpy as np, collections
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision

SRC = sys.argv[1] if len(sys.argv) > 1 else 0
IS_CAM = SRC == 0
lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
    base_options=mpp.BaseOptions(model_asset_path="face_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    output_face_blendshapes=True, num_faces=1))
pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
    base_options=mpp.BaseOptions(model_asset_path="pose_landmarker_lite.task"),
    running_mode=vision.RunningMode.VIDEO))

# thresholds = CHANGE from your own neutral baseline (tune using the live numbers)
T_MOUTH, T_PAIR, T_PAIN, T_BROW, T_COLOR, T_LIGHT = 0.03, 0.15, 0.5, 0.15, 2.5, 30
MIN_IOD, WIN, CAL_N = 60, 12, 40
KEYS = ["mouth", "smile", "eye", "brow", "bavg", "pain", "jaw"]
# breathing from shoulders
T_BREATH = 24      # breaths per minute above which we flag (resting is about 12-20)
Q_MIN = 0.20       # minimum signal quality (0-1) to trust the rate
BR_WIN, BR_MIN = 20.0, 12.0   # seconds of data used / needed
# breathing from open mouth
T_JAW_DELTA = 0.10 # how far above your neutral jaw level counts as "open"
JAW_WIN, JAW_MIN = 6.0, 4.0   # seconds of data used / needed
OPEN_FRAC = 0.60   # mouth must be open at least this fraction of the window
MAX_SWITCH = 4     # more open/close switches than this = talking or chanting

def cheek(frame, p, r):
    x, y, r = int(p[0]), int(p[1]), int(max(4, r))
    patch = frame[max(0, y-r):y+r, max(0, x-r):x+r]
    if patch.size == 0: return None
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    lab = lab[lab[:, 0] < 252]                      # ignore blown-out pixels
    return lab.mean(0) if len(lab) > 10 else None

def features(res, frame):
    H, W = frame.shape[:2]
    pts = np.array([[p.x*W, p.y*H] for p in res.face_landmarks[0]])
    bs = {b.category_name: b.score for b in res.face_blendshapes[0]}
    e = pts[263] - pts[33]; iod = np.linalg.norm(e); e = e / iod
    n = np.array([-e[1], e[0]])
    ht = lambda i: np.dot(pts[i] - pts[33], n) / iod
    yaw = np.linalg.norm(pts[1]-pts[33]) / np.linalg.norm(pts[263]-pts[1])
    avg = lambda a: (bs[a+"Left"] + bs[a+"Right"]) / 2
    diff = lambda a: bs[a+"Left"] - bs[a+"Right"]
    bavg = avg("browDown")
    pain = bavg + max(avg("cheekSquint"), avg("eyeSquint")) + max(avg("noseSneer"), avg("mouthUpperUp"))
    cl, cr = cheek(frame, pts[205], .12*iod), cheek(frame, pts[425], .12*iod)
    col = None
    if cl is not None and cr is not None and abs(cl[0]-cr[0]) < 60:
        col = ((cl[0]+cr[0])/2, (cl[1]+cr[1])/2)    # (L, a*)
    f = dict(mouth=ht(61)-ht(291), smile=diff("mouthSmile"), eye=diff("eyeBlink"),
             brow=diff("browDown"), bavg=bavg, pain=pain, col=col, jaw=bs["jawOpen"])
    return f, iod, yaw, pts

def breathing_rate(buf):
    """Estimate breaths/min from shoulder up-down motion. Returns (rate, quality) or None."""
    if len(buf) < 20: return None
    t = np.array([b[0] for b in buf]); v = np.array([b[1] for b in buf])
    keep = t >= t[-1] - BR_WIN
    t, v = t[keep], v[keep]
    if len(t) < 20 or t[-1] - t[0] < BR_MIN: return None
    fs = 10.0
    tt = np.arange(t[0], t[-1], 1/fs)
    x = np.interp(tt, t, v)
    x = x - np.polyval(np.polyfit(tt, x, 1), tt)            # remove slow drift
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)), n=1024)) ** 2
    fr = np.fft.rfftfreq(1024, 1/fs)
    band = (fr >= 0.1) & (fr <= 0.8)                        # 6 to 48 breaths/min
    if not band.any() or spec[band].sum() <= 0: return None
    sb, fb = spec[band], fr[band]
    pk = int(np.argmax(sb))
    q = sb[max(0, pk-8):pk+9].sum() / sb.sum()              # how peaked the spectrum is
    return fb[pk] * 60, float(q)

def mouth_state(buf, thr, now):
    """Return (open_fraction, switches) over the last JAW_WIN seconds, or None if not enough data."""
    if not buf or buf[-1][0] < now - 1.0: return None       # face was lost recently
    seg = [(t, v) for t, v in buf if t >= now - JAW_WIN]
    if len(seg) < 10 or seg[-1][0] - seg[0][0] < JAW_MIN: return None
    state = seg[0][1] > thr
    opened, switches = 0, 0
    for _, v in seg:
        if state and v < thr - 0.04: state = False; switches += 1
        elif (not state) and v > thr: state = True; switches += 1
        opened += state
    return opened / len(seg), switches

win = collections.deque(maxlen=WIN)
br_buf = collections.deque(maxlen=600)
jaw_buf = collections.deque(maxlen=400)
cal, base, last_ts = None, None, 0
cap = cv2.VideoCapture(SRC)
while cap.isOpened():
    ok, frame = cap.read()
    if not ok: break
    if IS_CAM: frame = cv2.flip(frame, 1)
    H, W = frame.shape[:2]
    ts = int(time.time()*1000) if IS_CAM else int(cap.get(cv2.CAP_PROP_POS_MSEC))
    ts = max(ts, last_ts + 1); last_ts = ts
    now = ts / 1000.0
    mpimg = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    res = lm.detect_for_video(mpimg, ts)
    pres = pose.detect_for_video(mpimg, ts)

    # ---- breathing from shoulder motion ----
    if pres.pose_landmarks:
        L = pres.pose_landmarks[0]
        a, b = L[11], L[12]
        if min(a.visibility, b.visibility) > 0.5:
            sw = np.hypot((a.x-b.x)*W, (a.y-b.y)*H)          # shoulder width in pixels
            if sw > 20: br_buf.append((now, ((a.y+b.y)/2*H)/sw))
    br = breathing_rate(br_buf)
    br_fast = False
    if br is None:
        secs = (br_buf[-1][0] - br_buf[0][0]) if len(br_buf) > 1 else 0
        br_txt = f"BREATHING (shoulders): measuring... {secs:.0f}s"
        br_col = (200, 200, 0)
    else:
        rate, q = br
        reliable = q >= Q_MIN
        br_fast = reliable and rate > T_BREATH
        br_txt = f"BREATHING (shoulders) {rate:.0f}/min  quality {q:.2f}" + ("" if reliable else "  (unreliable)")
        br_col = (0, 0, 255) if br_fast else ((0, 200, 0) if reliable else (128, 128, 128))

    mouth_txt, mouth_col, mouth_flag = "MOUTH: no usable face", (128, 128, 128), False
    status, color, lines = "NO FACE", (128, 128, 128), []
    if res.face_landmarks:
        f, iod, yaw, pts = features(res, frame)
        raw = (f"raw cheek a* {f['col'][1]:.1f}  L {f['col'][0]:.0f}"
               if f["col"] else "raw cheek color: none")
        cv2.putText(frame, raw, (10, H - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        if iod < MIN_IOD or not (0.75 < yaw < 1.33):
            status, color = "UNCERTAIN (face small or turned)", (0, 200, 255)
        else:
            win.append(f)
            jaw_buf.append((now, f["jaw"]))
            # ---- breathing from open mouth ----
            thr = (base["jaw"] if base else 0.03) + T_JAW_DELTA
            ms = mouth_state(jaw_buf, thr, now)
            if ms is None:
                mouth_txt, mouth_col = "MOUTH: measuring...", (200, 200, 0)
            else:
                frac, sw_n = ms
                mouth_flag = frac >= OPEN_FRAC and sw_n <= MAX_SWITCH
                mouth_txt = f"MOUTH open {frac*100:.0f}% of last {JAW_WIN:.0f}s, switches {sw_n}"
                if frac >= OPEN_FRAC and sw_n > MAX_SWITCH: mouth_txt += " (talking?)"
                mouth_col = (0, 0, 255) if mouth_flag else (0, 200, 0)
            if cal is not None:
                cal.append(f)
                status, color = f"CALIBRATING {len(cal)}/{CAL_N}: neutral face, hold still", (200, 200, 0)
                if len(cal) >= CAL_N:
                    base = {k: np.mean([c[k] for c in cal]) for k in KEYS}
                    cc = [c["col"] for c in cal if c["col"] is not None]
                    base["col"] = np.mean(cc, axis=0) if cc else None
                    cal = None; win.clear(); jaw_buf.clear()
            elif base is None:
                status, color = "Press C with a neutral face", (200, 200, 0)
            elif len(win) >= 5:
                m = {k: np.mean([w[k] for w in win]) for k in KEYS}
                cols = [w["col"] for w in win if w["col"] is not None]
                cm = np.mean(cols, axis=0) if cols else None
                d_mouth = abs(m["mouth"] - base["mouth"])
                d_smile = abs(m["smile"] - base["smile"])
                d_eye = abs(m["eye"] - base["eye"])
                d_brow = abs(m["brow"] - base["brow"])
                d_pain = m["pain"] - base["pain"]
                d_bavg = m["bavg"] - base["bavg"]
                flags = []
                if d_mouth > T_MOUTH or max(d_smile, d_eye, d_brow) > T_PAIR:
                    flags.append("ASYMMETRY/DROOP?")
                if d_pain > T_PAIN and d_bavg > T_BROW:      # needs brow lowering, so a smile is not pain
                    flags.append("PAIN-LIKE?")
                if mouth_flag and br_fast:
                    flags.append("HEAVY BREATHING (high confidence)")
                elif mouth_flag:
                    flags.append("MOUTH-OPEN BREATHING? (early, low confidence)")
                elif br_fast:
                    flags.append("FAST BREATHING?")
                d_col = 0.0
                col_ok = cm is not None and base["col"] is not None
                if col_ok:
                    if abs(cm[0] - base["col"][0]) > T_LIGHT:
                        flags.append("LIGHT CHANGE (color ignored)")
                    else:
                        d_col = cm[1] - base["col"][1]       # positive = redder
                        if d_col > T_COLOR: flags.append("REDNESS?")
                        elif d_col < -T_COLOR: flags.append("PALLOR?")
                lines = [f"mouth {d_mouth:.3f} smile {d_smile:.2f} eye {d_eye:.2f} brow {d_brow:.2f}",
                         f"pain {d_pain:.2f} (brow {d_bavg:.2f})  jaw open {m['jaw']:.2f}",
                         (f"COLOR change {d_col:+.1f}  (redder +, paler -)" if col_ok
                          else "COLOR: not measurable (recalibrate with C)"),
                         f"face size {iod:.0f}px  yaw {yaw:.2f}"]
                status = " | ".join(flags) or "NORMAL"
                color = (0, 0, 255) if flags else (0, 200, 0)
        for i in (33, 263, 61, 291, 205, 425):
            cv2.circle(frame, tuple(pts[i].astype(int)), 3, color, -1)
    cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    for i, t in enumerate(lines):
        cv2.putText(frame, t, (10, 60 + 25*i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(frame, br_txt, (10, H - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, br_col, 2)
    cv2.putText(frame, mouth_txt, (10, H - 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, mouth_col, 2)
    cv2.imshow("Facial indicator test (research, not diagnosis)", frame)
    k = cv2.waitKey(1) & 0xFF
    if k == 27: break
    if k in (ord("c"), ord("C")): cal, base = [], None; win.clear(); jaw_buf.clear()
    if k in (ord("r"), ord("R")): cal, base = None, None; win.clear(); br_buf.clear(); jaw_buf.clear()