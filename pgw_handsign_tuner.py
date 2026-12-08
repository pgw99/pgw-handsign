"""
pgw_handsign_tuner.py
=====================
[2단계] 손동작 뷰어 인식 품질 개선 작업본 (v3)

1단계 뷰어에서 "손 모양을 자주 헷갈린다"는 문제를 확인했고,
모델을 다시 학습하기 전에 입력 영상 쪽을 손봐서 얼마나 좋아지는지 실험했다.

반영된 것
  [O] 비율 유지   : 4:3 화면의 가운데 정사각형만 잘라 넣어 손이 옆으로 눌리지 않게 함
  [O] 해상도 상향 : 640x480 으로 받아 면적 평균(INTER_AREA)으로 축소
  [O] 대비 보정   : 밝기 채널에 CLAHE 적용 (어두운 곳 / 역광 대응)
  [O] 기준값 조절 : 실행 중 키보드로 확신도 기준 변경
  [O] 겹침 정리   : 같은 자리에 겹친 박스는 확신도가 가장 높은 하나만 남김      (v2 추가)
  [O] 판정 안정화 : 손을 프레임 사이에 이어 추적하고 최근 5장 결과로 다수결   (v2 추가)
  [O] 촬영/추론 분리 : 카메라는 백그라운드 스레드가 계속 읽고, 추론은 최신 한 장만 처리 (v3 추가)
                     추론은 멀티코어(num_threads=4) 사용
  [O] INT8 모델 적용 : 2단계에서 만든 int8 모델도 scale / zero_point 로 입출력 변환 (v3 추가)
                     화면에 추론 시간(ms)을 표시해 FP32 / INT8 속도 비교

실행:
  python3 pgw_handsign_tuner.py          # 기본 모델 (FP32)
  python3 pgw_handsign_tuner.py int8     # INT8 양자화 모델

키 조작:  [+]/[-] 확신도 기준 ±0.05   [c] 대비 보정 ON/OFF   [q] 종료
"""

import os
import sys
import threading
import time
from collections import Counter, deque

import cv2
import numpy as np

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    from tensorflow.lite import Interpreter


# ── 실험 변수 ────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
_MODELS = os.path.join(os.path.dirname(_HERE), "models")
WEIGHT_FILE_OPTIONS = {
    "fp32": [os.path.join(_HERE, "pgw_handsign_detector.tflite"),
             os.path.join(_MODELS, "pgw_handsign_detector.tflite")],
    "int8": [os.path.join(_HERE, "pgw_handsign_int8.tflite"),
             os.path.join(_MODELS, "pgw_handsign_int8.tflite")],
}

SIGNS = {1: ("Scissors", (255, 0, 0)), 2: ("Rock", (0, 255, 0)), 3: ("Paper", (0, 0, 255))}

FRAME_W, FRAME_H = 640, 480
INITIAL_CUT = 0.6        # 1단계(0.8)보다 낮춰서 시작
SQUARE_ROI = True
USE_CONTRAST = True
OVERLAP_LIMIT = 0.4      # 이 비율 이상 겹친 박스는 같은 손으로 보고 하나만 남김
VOTE_WINDOW = 5          # 다수결에 쓰는 최근 판정 개수
CPU_THREADS = 4          # 추론에 쓸 CPU 코어 수 (v3)


# ── v3: 백그라운드 촬영 ──────────────────────────────────────────
class LiveFeed(threading.Thread):
    """
    카메라를 별도 스레드에서 계속 읽어 가장 최근 한 장만 들고 있는다.
    추론이 끝날 때까지 촬영이 멈추지 않으므로 밀린 프레임 없이 최신 화면을 처리한다.
    """

    def __init__(self, device=0):
        super().__init__(daemon=True)
        self.cam = cv2.VideoCapture(device)
        self.cam.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
        self.cam.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
        self.cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cam.isOpened():
            raise RuntimeError("카메라 장치를 열지 못했습니다.")
        self._latest = None
        self._guard = threading.Lock()
        self._alive = True
        self.start()

    def run(self):
        while self._alive:
            ok, shot = self.cam.read()
            if ok:
                with self._guard:
                    self._latest = shot
            else:
                time.sleep(0.01)

    def snapshot(self):
        with self._guard:
            return None if self._latest is None else self._latest.copy()

    def close(self):
        self._alive = False
        self.join(timeout=1)
        self.cam.release()


# ── 전처리 ───────────────────────────────────────────────────────
def square_window(img):
    """가운데 정사각형 영역 (x, y, 한 변)"""
    rows, cols = img.shape[:2]
    if not SQUARE_ROI:
        return 0, 0, cols, rows
    edge = min(rows, cols)
    return (cols - edge) // 2, (rows - edge) // 2, edge, edge


EQUALIZER = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def brighten(img):
    """LAB 색공간의 밝기(L)만 국소 대비 보정"""
    lum, ca, cb = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
    return cv2.cvtColor(cv2.merge((EQUALIZER.apply(lum), ca, cb)), cv2.COLOR_LAB2BGR)


def prepare(patch, feed, contrast):
    side = (int(feed["shape"][2]), int(feed["shape"][1]))       # 모델 입력 크기 (w, h)
    small = cv2.resize(patch, side, interpolation=cv2.INTER_AREA)
    if contrast:
        small = brighten(small)
    signal = small[..., ::-1].astype(np.float32) / 127.5 - 1.0  # BGR→RGB, -1~1

    # v3: int8 모델은 실수값을 scale / zero_point 로 정수로 바꿔 넣는다
    kind = feed["dtype"]
    if kind in (np.int8, np.uint8):
        scale, zero = feed["quantization"]
        info = np.iinfo(kind)
        signal = np.clip(np.round(signal / scale + zero), info.min, info.max)
    return signal[np.newaxis].astype(kind)


def read_output(net, meta):
    """출력 텐서를 읽고, 정수형이면 실수로 되돌린다 (v3)"""
    raw = net.get_tensor(meta["index"])[0]
    if np.issubdtype(meta["dtype"], np.integer):
        scale, zero = meta["quantization"]
        if scale:
            raw = (raw.astype(np.float32) - zero) * scale
    return raw


# ── 검출 ─────────────────────────────────────────────────────────
def detect(net, feed, taps, img, cut, contrast):
    x, y, w, h = square_window(img)
    net.set_tensor(feed["index"], prepare(img[y:y + h, x:x + w], feed, contrast))
    start = time.perf_counter()
    net.invoke()
    infer_ms = (time.perf_counter() - start) * 1000.0

    conf, rect, kind = (read_output(net, taps[k]) for k in (0, 1, 3))

    hits = []
    for c, r, k in zip(conf, rect, kind):
        sign = int(k) + 1
        if c < cut or sign not in SIGNS:
            continue
        t, l, b, rt = np.clip(r, 0.0, 1.0)
        # 잘라낸 영역 기준 좌표를 전체 화면 좌표로 되돌림
        hits.append((sign, float(c),
                     (int(x + l * w), int(y + t * h)),
                     (int(x + rt * w), int(y + b * h))))
    return tidy_boxes(hits), infer_ms


# ── v2: 겹친 박스 정리 ───────────────────────────────────────────
def overlap(a, b):
    """두 박스 ((x1, y1), (x2, y2)) 가 겹치는 비율 (교집합 / 합집합)"""
    (ax1, ay1), (ax2, ay2) = a
    (bx1, by1), (bx2, by2) = b
    w = max(0, min(ax2, bx2) - max(ax1, bx1))
    h = max(0, min(ay2, by2) - max(ay1, by1))
    shared = w * h
    total = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - shared
    return shared / total if total > 0 else 0.0


def tidy_boxes(hits):
    """확신도 높은 순으로 보면서, 이미 남긴 박스와 많이 겹치면 버린다."""
    kept = []
    for hit in sorted(hits, key=lambda h: h[1], reverse=True):
        if all(overlap(hit[2:], k[2:]) < OVERLAP_LIMIT for k in kept):
            kept.append(hit)
    return kept


# ── v2: 판정 안정화 ──────────────────────────────────────────────
class SignHistory:
    """
    프레임이 바뀌어도 같은 자리에 있는 손은 같은 손으로 이어 붙이고,
    그 손의 최근 판정들 중 가장 많이 나온 모양을 화면에 보여준다.
    """

    def __init__(self, window=VOTE_WINDOW, patience=5, link=0.3):
        self.window = window        # 다수결에 쓰는 판정 개수
        self.patience = patience    # 이 프레임 수 넘게 안 보이면 기록 삭제
        self.link = link            # 이 비율 넘게 겹쳐야 같은 손으로 인정
        self.slots = []             # [{"box", "votes", "idle"}]

    def smooth(self, hits):
        free = set(range(len(self.slots)))
        result = []
        for sign, c, p1, p2 in hits:
            box = (p1, p2)
            score, idx = max(((overlap(box, self.slots[i]["box"]), i) for i in free),
                             default=(0.0, None))
            if idx is not None and score > self.link:
                slot = self.slots[idx]
                free.discard(idx)
            else:                                   # 새로 나타난 손
                slot = {"votes": deque(maxlen=self.window)}
                self.slots.append(slot)

            slot["box"], slot["idle"] = box, 0
            slot["votes"].append(sign)
            voted = Counter(slot["votes"]).most_common(1)[0][0]
            result.append((voted, c, p1, p2))

        for i in free:                              # 이번 프레임에 안 보인 손
            self.slots[i]["idle"] += 1
        self.slots = [s for s in self.slots if s["idle"] <= self.patience]
        return result


# ── 화면 ─────────────────────────────────────────────────────────
def overlay(img, hits, fps, infer_ms, cut, contrast, tag):
    if SQUARE_ROI:
        x, y, w, h = square_window(img)
        cv2.rectangle(img, (x, y), (x + w, y + h), (200, 200, 200), 1)

    for sign, c, p1, p2 in hits:
        name, tint = SIGNS[sign]
        cv2.rectangle(img, p1, p2, tint, 2)
        cv2.putText(img, f"{name}: {round(c * 100)}%".upper(), (p1[0], max(20, p1[1] - 7)),
                    cv2.FONT_HERSHEY_PLAIN, 1.2, tint, 2)

    status = f"{tag} | FPS {fps:.1f} | {infer_ms:.0f}ms | TH {cut:.2f} | CLAHE {'ON' if contrast else 'OFF'}"
    cv2.putText(img, status, (10, 25), cv2.FONT_HERSHEY_PLAIN, 1.2, (0, 255, 255), 2)


# ── 실행 ─────────────────────────────────────────────────────────
def load_model(tag):
    options = WEIGHT_FILE_OPTIONS[tag]
    path = next((p for p in options if os.path.isfile(p)), None)
    if path is None:
        raise FileNotFoundError(f"{tag} 검출 모델이 없습니다:\n  " + "\n  ".join(options))
    try:
        net = Interpreter(model_path=path, num_threads=CPU_THREADS)
    except TypeError:                               # num_threads 미지원 런타임
        net = Interpreter(model_path=path)
    net.allocate_tensors()
    feed = net.get_input_details()[0]
    print(f"model : {path}\ninput : {tuple(feed['shape'])}  {np.dtype(feed['dtype']).name}")
    return net, feed, net.get_output_details()


def launch(tag="fp32"):
    net, feed, taps = load_model(tag)
    cam = LiveFeed()
    history = SignHistory()
    cut, contrast = INITIAL_CUT, USE_CONTRAST
    fps, infer_avg, prev = 0.0, 0.0, time.time()

    try:
        while True:
            img = cam.snapshot()
            if img is None:
                time.sleep(0.01)
                continue

            hits, infer_ms = detect(net, feed, taps, img, cut, contrast)
            hits = history.smooth(hits)

            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - prev, 1e-6)       # 지수 이동 평균
            infer_avg = 0.9 * infer_avg + 0.1 * infer_ms
            prev = now

            overlay(img, hits, fps, infer_avg, cut, contrast, tag.upper())
            cv2.imshow("PGW HandSign Tuner v3", img)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key in (ord("+"), ord("=")):
                cut = min(0.95, cut + 0.05)
            elif key == ord("-"):
                cut = max(0.30, cut - 0.05)
            elif key == ord("c"):
                contrast = not contrast
    finally:
        print(f"[{tag}] 평균 FPS {fps:.1f}, 평균 추론 {infer_avg:.1f} ms")
        cam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    choice = sys.argv[1].lower() if len(sys.argv) > 1 else "fp32"
    if choice not in WEIGHT_FILE_OPTIONS:
        sys.exit("사용법: python3 pgw_handsign_tuner.py [fp32|int8]")
    launch(choice)
