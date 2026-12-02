"""
game_ball.py: 여러 공 후보 중에서 '경기 공' 하나를 골라 계속 따라가요.

YOLO는 사진 한 장씩 따로 봐요. 그래서
  - 슛할 때 공이 흐려지거나 손에 가려지면 그 장면에서는 공을 놓치고,
  - 경기장 옆 예비공도 똑같이 '공'이라고 찾아요.
사람은 앞뒤 장면(맥락)을 같이 봐서 이걸 구분해요. 이 파일이 그 맥락을 흉내 내요.

  1. 카메라 움직임 보정 (CameraMotion)
     중계 카메라는 공을 따라 좌우로 돌아요. 그러면 가만히 있는 예비공도 화면에서는 움직여 보여요.
     화면 전체가 얼마나 밀렸는지 재서 빼 주면 '경기장 기준 좌표'가 돼요.
  2. 후보마다 따라가기 (GameBallTracker)
     장면마다 찾은 공들을 앞 장면의 공과 이어 붙여요 (가까운 것끼리).
  3. 멈춘 공 걸러내기
     경기장 기준으로 1.5초 넘게 거의 안 움직인 공은 예비공(또는 공처럼 생긴 물체)으로 봐요.
  4. 경기 공 고르기
     움직이는 공 중 확신도가 높은 것을 경기 공으로 정하고, 한번 정하면 웬만하면 바꾸지 않아요.
  5. 안 보일 때 위치 추정
     경기 공을 놓치면, 직전 움직임(가로는 일정한 속도, 세로는 포물선)으로 0.8초까지 위치를 추정해요.
     추정한 위치 근처에서 공이 다시 보이면, 그게 같은 공이라고 보고 이어 붙여요.
"""

import collections

import cv2
import numpy as np


class CameraMotion:
    """화면 전체가 얼마나 밀렸는지 누적해요. 경기장 기준 좌표 = 화면 좌표 - total"""

    SMALL_W = 320                     # 작게 줄여서 계산해야 빨라요

    def __init__(self):
        self.reset()

    def reset(self):
        self.prev = None
        self.window = None
        self.total = np.zeros(2)

    def update(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        sw = self.SMALL_W
        sh = max(16, int(h * sw / w))
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
        if self.prev is None or self.prev.shape != small.shape:
            self.prev = small
            self.window = cv2.createHanningWindow((sw, sh), cv2.CV_32F)
            return self.total.copy()
        (dx, dy), response = cv2.phaseCorrelate(self.prev, small, self.window)
        self.prev = small
        # 장면이 바뀌거나(다른 카메라) 화면이 너무 복잡하면 측정이 불안정해요. 그럴 땐 무시해요.
        if response > 0.08 and abs(dx) < sw / 4 and abs(dy) < sh / 4:
            self.total += np.array([dx, dy]) * (w / sw)
        return self.total.copy()


class GameBallTracker:
    STILL_SEC = 1.5          # 이만큼 지켜봤는데
    STILL_FRAC = 0.02        # 영역 너비의 2%도 안 움직였으면 '멈춘 공'
    PREDICT_SEC = 0.8        # 경기 공을 놓쳤을 때 위치를 추정하는 최대 시간
    FORGET_SEC = 3.0         # 이만큼 안 보인 후보는 잊어요
    LOW_CONF = 0.2           # 이미 따라가던 경기 공을 이어 붙일 때는 이 정도 확신도면 돼요

    def __init__(self):
        self.reset()

    def reset(self):
        self.tracks = {}             # 후보 번호 → 기록
        self.next_id = 0
        self.game_id = None
        self.game_hist = collections.deque(maxlen=20)    # 경기 공이 보였던 (시간, 경기장 x, 경기장 y)
        self.game_size = 20.0
        self.game_conf = 0.0
        self.width = 1000.0

    # ------------------------------------------------------------------ 이어 붙이기
    def _associate(self, t, centers, width):
        """이번 장면의 공들을 기존 후보와 가까운 것끼리 이어요. 결과: 공마다 후보 번호."""
        ids = [None] * len(centers)
        free = set(range(len(centers)))
        order = sorted(self.tracks, key=lambda k: (k != self.game_id, t - self.tracks[k]["last"]))
        for tid in order:
            tr = self.tracks[tid]
            dt = t - tr["last"]
            guess = tr["pos"] + tr["vel"] * dt                  # 그 후보가 지금쯤 있을 곳
            gate = 0.04 * width + np.linalg.norm(tr["vel"]) * dt * 1.5
            best, best_d = None, gate
            for i in free:
                d = np.linalg.norm(centers[i] - guess)
                if d < best_d:
                    best, best_d = i, d
            if best is not None:
                ids[best] = tid
                free.discard(best)
        for i in free:
            ids[i] = self.next_id
            self.next_id += 1
        return ids

    # ------------------------------------------------------------------ 추정
    def predict(self, t):
        """경기 공의 경기장 기준 위치를 추정해요. 가로는 일정한 속도, 세로는 포물선(중력)으로."""
        if not self.game_hist:
            return None
        last_t = self.game_hist[-1][0]
        if t - last_t > self.PREDICT_SEC:
            return None
        dt = t - last_t
        # 최근 0.5초 안의 마지막 몇 점만 써요. 오래된 점(드리블 중)이 섞이면 슛 궤적이 틀어져요.
        pts = np.array([p for p in self.game_hist if last_t - p[0] <= 0.5][-5:])
        if len(pts) >= 4 and pts[-1, 0] - pts[0, 0] >= 0.2:
            # 포물선(세로)이 최근 점들에 딱 맞고, 아래로 떨어지는 모양일 때만 포물선으로 추정해요.
            ts = pts[:, 0] - last_t
            fy = np.polyfit(ts, pts[:, 2], 2)
            rms = np.sqrt(np.mean((np.polyval(fy, ts) - pts[:, 2]) ** 2))
            if fy[0] > 0 and rms < max(3.0, 0.003 * self.width):
                fx = np.polyfit(ts, pts[:, 1], 1)
                return np.array([np.polyval(fx, dt), np.polyval(fy, dt)])
        if len(pts) >= 3 and pts[-1, 0] - pts[-3, 0] > 0:
            # 아니면 마지막 3점으로 속도만 구해서 직선으로 (등속)
            ts = pts[-3:, 0] - last_t
            vx = np.polyfit(ts, pts[-3:, 1], 1)[0]
            vy = np.polyfit(ts, pts[-3:, 2], 1)[0]
            return pts[-1, 1:] + np.array([vx, vy]) * dt
        if len(pts) >= 2 and pts[-1, 0] > pts[-2, 0]:
            vel = (pts[-1, 1:] - pts[-2, 1:]) / (pts[-1, 0] - pts[-2, 0])
            return pts[-1, 1:] + vel * (t - last_t)
        return pts[-1, 1:].copy()

    # ------------------------------------------------------------------ 한 장면 처리
    def update(self, t, boxes, confs, cam, width, show_conf=0.3):
        """
        t: 시간(초), boxes: (n, 4) 화면 좌표 박스, confs: (n,), cam: CameraMotion.total, width: 영역 너비
        show_conf: 새 경기 공으로 정하거나 다른 공을 보여 줄 때 필요한 확신도 (조절 창의 슬라이더)
        돌려주는 것: 그릴 것 목록, 경기 공 궤적(화면 좌표)
        """
        self.width = width
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
        confs = np.asarray(confs, dtype=float).reshape(-1)
        centers = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], axis=1) - cam \
            if len(boxes) else np.zeros((0, 2))
        ids = self._associate(t, centers, width)

        for tid, c, box, conf in zip(ids, centers, boxes, confs):
            tr = self.tracks.get(tid)
            if tr is None:
                tr = self.tracks[tid] = {"first": t, "hist": collections.deque(maxlen=60), "vel": np.zeros(2),
                                         "pos": c, "was_game": False}
            dt = t - tr["hist"][-1][0] if tr["hist"] else 0
            if dt > 0:
                tr["vel"] = 0.5 * tr["vel"] + 0.5 * (c - tr["pos"]) / dt
            tr["pos"], tr["box"], tr["conf"], tr["last"] = c, box, conf, t
            tr["hist"].append((t, c[0], c[1]))
        for tid in [k for k, tr in self.tracks.items() if t - tr["last"] > self.FORGET_SEC]:
            del self.tracks[tid]
            if tid == self.game_id:
                self.game_id = None

        for tr in self.tracks.values():
            recent = np.array([(x, y) for (tt, x, y) in tr["hist"] if t - tt <= 2.5])
            spread = np.ptp(recent, axis=0).max() if len(recent) else 0
            tr["moving"] = spread >= self.STILL_FRAC * width
            tr["ever_moved"] = tr.get("ever_moved", False) or tr["moving"]
            tr["watched"] = t - tr["first"]
            tr["still"] = tr["watched"] >= self.STILL_SEC and not tr["moving"]

        visible = [tid for tid in set(ids) if tid in self.tracks]
        moving = [tid for tid in visible if self.tracks[tid]["moving"]]

        def best(cands, min_conf):
            cands = [k for k in cands if self.tracks[k]["conf"] >= min_conf]
            return max(cands, key=lambda k: self.tracks[k]["conf"]) if cands else None

        # 경기 공 고르기
        game_visible = self.game_id in visible
        if game_visible:
            cur = self.tracks[self.game_id]
            if not cur["ever_moved"] and cur["watched"] >= 0.5:
                # 처음에 잘못 고른 경우: 한 번도 안 움직인 공보다 움직이는 공이 경기 공일 가능성이 높아요
                switch = best([k for k in moving if k != self.game_id], show_conf)
            elif cur["still"]:
                # 경기 공이 오래 가만히 있어요 (자유투 준비 등). 다른 공이 확실히 움직일 때만 바꿔요.
                switch = best([k for k in moving if k != self.game_id], max(show_conf, 0.5))
            else:
                switch = None
            if switch is not None:
                self.game_id = switch
                self.game_hist.clear()
        if not game_visible:
            pred = self.predict(t)
            chosen = None
            if pred is not None:                                    # 놓친 경기 공이 추정 위치 근처에 다시 나타났나?
                dt = t - self.game_hist[-1][0]
                radius = 0.06 * width + 0.6 * width * dt
                near = [(np.linalg.norm(self.tracks[k]["pos"] - pred), k) for k in visible
                        if self.tracks[k]["conf"] >= self.LOW_CONF and not self.tracks[k]["still"]]
                near = [(d, k) for d, k in near if d < radius]
                if near:
                    chosen = min(near)[1]
            if chosen is None and pred is None:                     # 아예 처음이거나 오래 놓쳤으면 새로 고르기
                # 움직이는 공 > 아직 모르는 공 순서로. 멈춘 공(예비공)은 고르지 않아요.
                chosen = best(moving, show_conf) or best(
                    [k for k in visible if not self.tracks[k]["still"]], show_conf)
            if chosen is not None:
                if chosen != self.game_id:
                    self.game_hist.clear() if pred is None else None
                self.game_id = chosen
                game_visible = True

        items = []
        if game_visible:
            tr = self.tracks[self.game_id]
            tr["was_game"] = True
            self.game_hist.append((t, tr["pos"][0], tr["pos"][1]))
            self.game_size = max(8.0, float(max(tr["box"][2] - tr["box"][0], tr["box"][3] - tr["box"][1])))
            self.game_conf = float(tr["conf"])
            items.append({"kind": "game", "box": tr["box"], "conf": tr["conf"]})
        else:
            pred = self.predict(t)
            if pred is not None:
                cx, cy = pred + cam
                r = self.game_size / 2
                items.append({"kind": "pred", "box": np.array([cx - r, cy - r, cx + r, cy + r]), "conf": None})
        for k in visible:
            if k == self.game_id and game_visible:
                continue
            tr = self.tracks[k]
            if tr["conf"] >= show_conf or tr["still"]:
                items.append({"kind": "still" if tr["still"] else "other", "box": tr["box"], "conf": tr["conf"]})

        trail = [(x + cam[0], y + cam[1]) for (tt, x, y) in self.game_hist if t - tt <= 1.5]
        if items and items[0]["kind"] == "pred":
            b = items[0]["box"]
            trail.append(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2))
        return items, trail

    def status(self):
        n_still = sum(1 for tr in self.tracks.values() if tr.get("still"))
        return n_still
