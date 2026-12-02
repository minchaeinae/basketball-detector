"""
shot_analysis.py: 녹화한 장면들에서 슈터의 관절과 공을 찾아 슈팅 자세를 분석해요.

포즈 추정(pose estimation): 사람 몸의 관절 17개 위치를 찾는 일이에요 (COCO 키포인트).
  0 코  1·2 눈  3·4 귀  5·6 어깨  7·8 팔꿈치  9·10 손목  11·12 고관절  13·14 무릎  15·16 발목
  (홀수 = 왼쪽, 짝수 = 오른쪽. 화면에 보이는 사람 기준 왼쪽/오른쪽이에요)

각도는 관절 점 3개로 구해요. 예) 무릎 각도 = 고관절-무릎-발목이 이루는 각 (180도 = 쭉 편 다리)
사진은 2D라서, 슈터를 옆에서 찍은 장면일수록 실제 각도에 가까워요.
"""

import warnings

import numpy as np

from game_ball import CameraMotion, GameBallTracker

# 관절이 안 보인 장면은 nan으로 두기 때문에, 평균을 낼 게 없다는 경고가 자주 나와요. 정상이라 숨겨요.
for _msg in ("Mean of empty slice", "All-NaN slice encountered", "invalid value encountered"):
    warnings.filterwarnings("ignore", message=_msg)

NAMES = ["코", "왼눈", "오른눈", "왼귀", "오른귀", "왼어깨", "오른어깨", "왼팔꿈치", "오른팔꿈치",
         "왼손목", "오른손목", "왼고관절", "오른고관절", "왼무릎", "오른무릎", "왼발목", "오른발목"]
SIDE = {  # 쪽마다 관절 번호
    "왼쪽": {"shoulder": 5, "elbow": 7, "wrist": 9, "hip": 11, "knee": 13, "ankle": 15},
    "오른쪽": {"shoulder": 6, "elbow": 8, "wrist": 10, "hip": 12, "knee": 14, "ankle": 16},
}
BONES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14),
         (14, 16), (0, 5), (0, 6)]
KPT_CONF = 0.3          # 이보다 확신도가 낮은 관절은 '안 보임'으로 쳐요


# ---------------------------------------------------------------------- 기본 계산
def angle(a, b, c):
    """점 a-b-c에서 b의 각도 (도). 점이 없으면 nan"""
    a, b, c = (np.asarray(p, dtype=float) for p in (a, b, c))
    ba, bc = a - b, c - b
    n = np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1)
    cos = np.sum(ba * bc, axis=-1) / np.where(n == 0, np.nan, n)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def lean_from_vertical(hip, shoulder):
    """고관절→어깨 선이 수직(위쪽)에서 기운 각도 (도). 화면은 y가 아래로 커져요."""
    v = np.asarray(shoulder, dtype=float) - np.asarray(hip, dtype=float)
    return np.degrees(np.arctan2(np.abs(v[..., 0]), -v[..., 1]))


def smooth(x, k=5):
    """nan을 건너뛰는 이동 평균 (관절 위치가 장면마다 조금씩 떨리는 걸 줄여요)"""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    h = k // 2
    for i in range(len(x)):
        out[i] = np.nanmean(x[max(0, i - h): i + h + 1], axis=0)
    out[np.isnan(x)] = np.nan                  # 원래 없던 관절을 만들어 내지는 않아요
    return out


def fill_gaps(x, max_gap=4):
    """짧게 빠진 장면(관절을 못 찾은 장면)은 앞뒤 값으로 채워요."""
    x = np.asarray(x, dtype=float).copy()
    flat = x.reshape(len(x), -1)
    for j in range(flat.shape[1]):
        col = flat[:, j]
        good = np.where(~np.isnan(col))[0]
        if len(good) < 2:
            continue
        for g0, g1 in zip(good[:-1], good[1:]):
            if 1 < g1 - g0 <= max_gap + 1:
                col[g0:g1 + 1] = np.linspace(col[g0], col[g1], g1 - g0 + 1)
    return flat.reshape(x.shape)


# ---------------------------------------------------------------------- 사람 이어 붙이기
def link_people(people_per_frame):
    """
    장면마다 찾은 사람들을 앞 장면의 사람과 이어요 (박스가 가장 많이 겹치는 사람끼리).
    people_per_frame: [[{'box': (4,), 'kpts': (17,3)}, ...], ...]
    돌려주는 것: {사람 번호: {장면 번호: person}}
    """
    tracks, last = {}, {}
    next_id = 0
    for f, people in enumerate(people_per_frame):
        used = set()
        for p in people:
            best, best_iou = None, 0.3
            for tid, (lf, lp) in last.items():
                if tid in used or f - lf > 5:
                    continue
                iou = box_iou(p["box"], lp["box"])
                if iou > best_iou:
                    best, best_iou = tid, iou
            if best is None:
                best = next_id
                next_id += 1
            used.add(best)
            tracks.setdefault(best, {})[f] = p
            last[best] = (f, p)
    return tracks


def box_iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0


# ---------------------------------------------------------------------- 분석
class ShotAnalysis:
    """
    frames: BGR 장면 목록, times: 장면마다 실제 시간(초, 느리게 재생한 경우 이미 보정된 값)
    pose_model, ball_model: ultralytics YOLO
    """

    def __init__(self, frames, times, pose_model, ball_model, imgsz=960, pose_imgsz=640, progress=None):
        self.frames, self.times = frames, np.asarray(times, dtype=float)
        n = len(frames)
        self.people = []                    # 장면마다 사람 목록
        self.ball = np.full((n, 2), np.nan)  # 장면마다 경기 공 중심 (추정 포함)
        self.ball_seen = np.zeros(n, bool)   # 실제로 찾은 장면인지 (추정이 아니라)
        self.ball_size = np.full(n, np.nan)
        self.cam = np.zeros((n, 2))          # 카메라 움직임 (경기장 기준 좌표 = 화면 좌표 - cam)
        camera, tracker = CameraMotion(), GameBallTracker()
        w = frames[0].shape[1] if n else 1
        for i, frame in enumerate(frames):
            # 사람은 공보다 훨씬 커서 640으로도 충분해요 (더 빨라요). 공은 작아서 960으로 찾아요.
            r = pose_model.predict(frame, imgsz=pose_imgsz, conf=0.25, verbose=False)[0]
            kp = r.keypoints.data.cpu().numpy() if r.keypoints is not None else np.zeros((0, 17, 3))
            bx = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
            self.people.append([{"box": b, "kpts": k} for b, k in zip(bx, kp)])

            rb = ball_model.predict(frame, imgsz=imgsz, conf=0.15, verbose=False)[0]
            self.cam[i] = camera.update(frame)
            items, _ = tracker.update(self.times[i], rb.boxes.xyxy.cpu().numpy(), rb.boxes.conf.cpu().numpy(),
                                      self.cam[i], w, show_conf=0.3)
            for it in items:
                if it["kind"] in ("game", "pred"):
                    b = it["box"]
                    self.ball[i] = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
                    self.ball_size[i] = max(b[2] - b[0], b[3] - b[1])
                    self.ball_seen[i] = it["kind"] == "game"
            if progress:
                progress(i + 1, n)
        self.tracks = link_people(self.people)
        self.choose_shooter()

    # ------------------------------------------------------------------ 슈터 고르기
    def choose_shooter(self, track_id=None):
        """공에 손목이 가장 자주 가까이 있었던 사람을 슈터로 골라요. 공이 없으면 가장 크게 보이는 사람."""
        if not self.tracks:
            self.shooter, self.kpts = None, None
            return
        if track_id is None:
            def score(tid):
                near, area = 0, 0
                for f, p in self.tracks[tid].items():
                    area += (p["box"][2] - p["box"][0]) * (p["box"][3] - p["box"][1])
                    if self.ball_seen[f]:
                        k = p["kpts"]
                        wr = [k[j, :2] for j in (9, 10) if k[j, 2] > KPT_CONF]
                        h = p["box"][3] - p["box"][1]
                        if wr and min(np.linalg.norm(np.array(wr) - self.ball[f], axis=1)) < 0.25 * h:
                            near += 1
                return (near, area)
            track_id = max(self.tracks, key=score)
        self.shooter = track_id
        n = len(self.frames)
        kpts = np.full((n, 17, 3), np.nan)
        for f, p in self.tracks[track_id].items():
            kpts[f] = p["kpts"]
        xy = kpts[..., :2].copy()
        xy[kpts[..., 2] < KPT_CONF] = np.nan                     # 잘 안 보이는 관절은 비워 두기
        self.kpts = smooth(fill_gaps(xy), 3)
        self.compute()

    def shooter_at(self, f, x, y):
        """화면을 클릭한 위치에 있는 사람 번호"""
        for tid, frames in self.tracks.items():
            p = frames.get(f)
            if p is not None and p["box"][0] <= x <= p["box"][2] and p["box"][1] <= y <= p["box"][3]:
                return tid
        return None

    # ------------------------------------------------------------------ 각도와 순간들
    def compute(self):
        k = self.kpts
        conf_side = {}
        for side, j in SIDE.items():
            conf_side[side] = np.sum(~np.isnan(k[:, [j["hip"], j["knee"], j["ankle"]], 0]))
        self.leg_side = max(conf_side, key=conf_side.get)       # 다리가 더 잘 보이는 쪽
        L = SIDE[self.leg_side]

        # 슈팅 손: 공과 더 가까운 손목 (공이 없으면 더 높이 올라간 손목)
        dist = {}
        for side, j in SIDE.items():
            d = np.linalg.norm(k[:, j["wrist"]] - self.ball, axis=1)
            dist[side] = np.nanmedian(d) if np.isfinite(d).any() else np.inf
        if all(np.isinf(v) for v in dist.values()):
            dist = {s: np.nanmin(k[:, j["wrist"], 1]) if np.isfinite(k[:, j["wrist"], 1]).any() else np.inf
                    for s, j in SIDE.items()}
        self.arm_side = min(dist, key=dist.get)
        A = SIDE[self.arm_side]

        self.angles = {
            "무릎": angle(k[:, L["hip"]], k[:, L["knee"]], k[:, L["ankle"]]),
            "고관절": angle(k[:, L["shoulder"]], k[:, L["hip"]], k[:, L["knee"]]),
            "상체 기울기": lean_from_vertical((k[:, 11] + k[:, 12]) / 2, (k[:, 5] + k[:, 6]) / 2),
            "팔꿈치": angle(k[:, A["shoulder"]], k[:, A["elbow"]], k[:, A["wrist"]]),
            "어깨(팔 든 각도)": angle(k[:, A["hip"]], k[:, A["shoulder"]], k[:, A["elbow"]]),
        }
        # 몸 크기: 코~발목 거리 중 큰 값 (높이를 '키의 몇 배'로 말하려고)
        ankle_mid = np.nanmean(k[:, [15, 16]], axis=1)
        self.body_h = np.nanmax(np.linalg.norm(k[:, 0] - ankle_mid, axis=1)) if np.isfinite(k[:, 0]).any() else np.nan
        self.find_events()

    def find_events(self):
        n = len(self.frames)
        A = SIDE[self.arm_side]
        wrist = self.kpts[:, A["wrist"]]
        d = np.linalg.norm(self.ball - wrist, axis=1)
        contact = max(np.nanmedian(self.ball_size[self.ball_seen]) * 1.5 if self.ball_seen.any() else 0,
                      0.08 * (self.body_h if np.isfinite(self.body_h) else 200))
        self.release = None
        # 릴리스: 공이 손목 근처에 있다가, 그다음 장면들에서 멀어지면서 위로 올라가는 마지막 순간
        for f in range(n - 3):
            if not (d[f] < contact):
                continue
            ahead = d[f + 1: f + 4]
            up = self.ball[f + 1: f + 4, 1] - self.ball[f, 1]
            if np.all(ahead[np.isfinite(ahead)] > contact) and np.isfinite(ahead).sum() >= 2 \
                    and np.nanmean(up) < 0:
                self.release = f
        if self.release is None and np.isfinite(wrist[:, 1]).any():
            self.release = int(np.nanargmin(wrist[:, 1]))           # 공을 못 찾으면: 손목이 가장 높은 순간
        knee = self.angles["무릎"]
        before = knee[: (self.release or n) + 1]
        self.dip = int(np.nanargmin(before)) if np.isfinite(before).any() else None   # 무릎을 가장 많이 굽힌 순간

        self.summary = {}
        r = self.release
        if r is not None:
            for name, a in self.angles.items():
                if np.isfinite(a[r]):
                    self.summary[f"릴리스 때 {name}"] = f"{a[r]:.0f}°"
        if self.dip is not None and np.isfinite(knee[self.dip]):
            self.summary["가장 굽힌 무릎"] = f"{knee[self.dip]:.0f}°"
            if r is not None and r > self.dip:
                self.summary["굽힘 → 릴리스 시간"] = f"{self.times[r] - self.times[self.dip]:.2f}초"
        # 발사 각도: 릴리스 직후 공이 날아가는 방향 (경기장 기준 좌표로, 카메라 움직임 뺀 값)
        self.launch = None
        if r is not None:
            seg = [f for f in range(r + 1, min(n, r + 8)) if self.ball_seen[f]]
            if len(seg) >= 2:
                p = self.ball[seg] - self.cam[seg]
                t = self.times[seg]
                vx, vy = np.polyfit(t, p[:, 0], 1)[0], np.polyfit(t, p[:, 1], 1)[0]
                self.launch = float(np.degrees(np.arctan2(-vy, abs(vx))))
                self.summary["공 발사 각도"] = f"{self.launch:.0f}° (위쪽이 +)"
            ankle_y = np.nanmean(self.kpts[r, [15, 16], 1])
            if np.isfinite(self.body_h) and np.isfinite(ankle_y) and np.isfinite(wrist[r, 1]):
                self.summary["릴리스 높이"] = f"키의 {(ankle_y - wrist[r, 1]) / self.body_h:.2f}배"

    # ------------------------------------------------------------------ 그리기용
    def trail(self, joint, upto, now):
        """관절(또는 'ball')이 처음부터 upto 장면까지 지나간 길. 카메라 움직임을 보정해서 now 장면 좌표로."""
        pts = self.ball[: upto + 1] if joint == "ball" else self.kpts[: upto + 1, joint]
        pts = pts - self.cam[: upto + 1] + self.cam[now]
        return [tuple(p) for p in pts if np.all(np.isfinite(p))]
