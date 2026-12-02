"""
shot_form.py: 슈팅 자세 분석기 (유튜브 영상 녹화 → 관절과 공 분석 → 다시 보기)

    python shot_form.py                    # 유튜브 화면을 녹화해서 분석
    python shot_form.py --video 슛.mp4      # 내 영상 파일을 분석 (옆에서 찍으면 가장 정확해요)

1. 유튜브에서 슈팅 장면 바로 앞까지 영상을 돌려 두세요. 슈터를 옆에서 찍은 장면이 가장 정확해요.
2. '영상 영역 고르기'로 영상 부분을 고르고, 재생 속도를 정하세요.
   유튜브를 0.5배나 0.25배로 느리게 틀면 같은 동작을 더 많은 장면으로 담아서 릴리스 순간을 잘 잡아요.
3. '녹화 시작'을 누르고 3초 안에 유튜브를 재생하세요. 정한 시간만큼 화면을 녹화해요.
4. 녹화가 끝나면 장면마다 관절(포즈 모델)과 공(농구공 모델)을 찾아서 분석해요.
5. 다시 보기 화면에서 뼈대, 관절과 공이 지나간 길, 각도 그래프, 릴리스 순간을 볼 수 있어요.
"""

import argparse
import pathlib
import threading
import time
import tkinter as tk

import cv2
import mss
import numpy as np
from PIL import Image, ImageDraw, ImageTk
from ultralytics import YOLO

from shot_analysis import BONES, SIDE, ShotAnalysis
from watch_youtube import (BG, BUTTON_BG, DIM, KFONT, PANEL_BG, TEXT, hide_from_capture, load_font,
                           pick_region)

HERE = pathlib.Path(__file__).resolve().parent
MAX_W = 1280                 # 녹화한 장면을 이 너비까지 줄여서 저장 (메모리와 분석 시간 절약)
VIEW_W, VIEW_H = 900, 506    # 다시 보기 화면 크기
GRAPH_H = 200

# 궤적 색: (이름, 관절 종류 또는 'ball', RGB)
TRAILS = [("공", "ball", (255, 150, 60)), ("손목", "wrist", (255, 225, 90)), ("팔꿈치", "elbow", (255, 130, 210)),
          ("어깨", "shoulder", (120, 200, 255)), ("고관절", "hip", (120, 230, 140)),
          ("무릎", "knee", (90, 150, 255)), ("발목", "ankle", (200, 160, 255))]
ANGLE_COLORS = {"무릎": "#5a96ff", "고관절": "#78e68c", "상체 기울기": "#e8ebf5", "팔꿈치": "#ff82d2",
                "어깨(팔 든 각도)": "#78c8ff"}


def btn(parent, text, command, bg=BUTTON_BG, bold=False):
    b = tk.Label(parent, text=text, font=(KFONT, 10 if bold else 9, "bold" if bold else "normal"), fg=TEXT,
                 bg=bg, padx=10, pady=5, cursor="hand2")
    b.bind("<Button-1>", lambda e: command())
    return b


# ---------------------------------------------------------------------- 녹화
class Recorder(threading.Thread):
    """정한 영역을 초당 최대 30장씩 녹화해요 (분석은 나중에 해서 장면을 놓치지 않아요)."""

    def __init__(self, region, seconds, fps=30):
        super().__init__(daemon=True)
        self.region, self.seconds, self.fps = region, seconds, fps
        self.frames, self.times = [], []
        self.stop_flag = False

    def run(self):
        left, top, w, h = self.region
        scale = min(1.0, MAX_W / w)
        with mss.mss() as sct:
            t0 = time.perf_counter()
            next_t = t0
            while not self.stop_flag and time.perf_counter() - t0 < self.seconds:
                frame = np.asarray(sct.grab({"left": left, "top": top, "width": w, "height": h}))[:, :, :3]
                if scale < 1.0:
                    frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
                self.frames.append(np.ascontiguousarray(frame))
                self.times.append(time.perf_counter() - t0)
                next_t += 1 / self.fps
                time.sleep(max(0.0, next_t - time.perf_counter()))


# ---------------------------------------------------------------------- 앱
class App:
    def __init__(self, root, pose_model, ball_model, video=None):
        self.root, self.pose_model, self.ball_model = root, pose_model, ball_model
        self.region = None
        self.analysis = None
        self.font = load_font(15)
        self.small_font = load_font(12)
        root.title("슈팅 자세 분석기")
        root.configure(bg=BG)
        root.attributes("-topmost", True)
        root.update_idletasks()
        hide_from_capture(root)                  # 녹화할 때 이 창이 찍히지 않게
        self.body = tk.Frame(root, bg=BG)
        self.body.pack(fill="both", expand=True)
        if video:
            self.root.after(100, lambda: self.load_video(video))
        else:
            self.show_setup()

    def clear(self):
        for w in self.body.winfo_children():
            w.destroy()

    # ------------------------------------------------------------------ 1. 녹화 준비
    def show_setup(self):
        self.clear()
        self.root.attributes("-topmost", True)
        p = tk.Frame(self.body, bg=PANEL_BG, padx=16, pady=14)
        p.pack(padx=12, pady=12)
        tk.Label(p, text="슈팅 자세 분석기", font=(KFONT, 15, "bold"), fg=TEXT, bg=PANEL_BG).pack(anchor="w")
        tk.Label(p, text="1. 유튜브에서 슈팅 장면 바로 앞까지 돌려 두세요 (옆에서 찍은 장면이 가장 정확해요)\n"
                         "2. 영상 영역을 고르고, 유튜브 재생 속도를 똑같이 맞춰 주세요\n"
                         "3. 녹화 시작을 누르고 3초 안에 유튜브를 재생하세요",
                 font=(KFONT, 9), fg=DIM, bg=PANEL_BG, justify="left").pack(anchor="w", pady=(4, 10))

        self.region_label = tk.Label(p, font=(KFONT, 9), fg=TEXT, bg=PANEL_BG)
        self.region_label.pack(anchor="w")
        btn(p, "영상 영역 고르기", self.choose_region).pack(anchor="w", pady=(4, 10))

        self.speed = tk.DoubleVar(value=0.5)
        self.seconds = tk.IntVar(value=6)
        for title, var, options, fmt in (("유튜브 재생 속도 (느리게 틀수록 장면이 촘촘해요)", self.speed,
                                          (1.0, 0.5, 0.25), "{:g}배"),
                                         ("녹화 시간", self.seconds, (4, 6, 10, 16), "{}초")):
            tk.Label(p, text=title, font=(KFONT, 9), fg=DIM, bg=PANEL_BG).pack(anchor="w", pady=(6, 2))
            row = tk.Frame(p, bg=PANEL_BG)
            row.pack(anchor="w")
            for v in options:
                tk.Radiobutton(row, text=fmt.format(v), value=v, variable=var, indicatoron=0, font=(KFONT, 9),
                               fg=TEXT, bg=BUTTON_BG, selectcolor="#3d5afe", activebackground=BUTTON_BG,
                               activeforeground=TEXT, relief="flat", padx=8, pady=2).pack(side="left", padx=(0, 4))
        self.status = tk.Label(p, font=(KFONT, 11, "bold"), fg="#ffd23f", bg=PANEL_BG)
        self.status.pack(anchor="w", pady=(12, 4))
        self.rec_button = btn(p, "● 녹화 시작", self.start_countdown, bg="#c62828", bold=True)
        self.rec_button.pack(fill="x")
        self.update_region_label()

    def update_region_label(self):
        text = "영역: 아직 안 골랐어요" if not self.region else "영역: {2}×{3} (왼쪽 위 {0}, {1})".format(*self.region)
        self.region_label.config(text=text)

    def choose_region(self):
        self.root.withdraw()
        box = pick_region(self.root)
        self.root.deiconify()
        if box:
            self.region = box
        self.update_region_label()

    def start_countdown(self, n=3):
        if not self.region:
            self.status.config(text="먼저 영상 영역을 골라 주세요")
            return
        if n > 0:
            self.status.config(text=f"{n}초 뒤 녹화 시작! 유튜브를 재생하세요")
            self.root.after(1000, lambda: self.start_countdown(n - 1))
            return
        self.rec = Recorder(self.region, self.seconds.get())
        self.rec.start()
        self.rec_started = time.time()
        self.rec_button.config(text="■ 녹화 멈추기", bg="#444a60")
        self.rec_button.bind("<Button-1>", lambda e: setattr(self.rec, "stop_flag", True))
        self.poll_recording()

    def poll_recording(self):
        if self.rec.is_alive():
            self.status.config(text=f"녹화 중... {time.time() - self.rec_started:.1f}초 / {len(self.rec.frames)}장")
            self.root.after(100, self.poll_recording)
            return
        frames, times = self.rec.frames, np.array(self.rec.times) * self.speed.get()   # 느리게 틀었으면 실제 시간으로
        if len(frames) < 5:
            self.status.config(text="장면이 너무 적어요. 다시 녹화해 주세요")
            return
        self.analyze(frames, times)

    # ------------------------------------------------------------------ 영상 파일
    def load_video(self, path, max_frames=400):
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        frames = []
        while len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1] > MAX_W:
                s = MAX_W / frame.shape[1]
                frame = cv2.resize(frame, (MAX_W, int(frame.shape[0] * s)), interpolation=cv2.INTER_AREA)
            frames.append(frame)
        cap.release()
        if len(frames) < 5:
            tk.Label(self.body, text=f"영상을 읽지 못했어요: {path}", font=(KFONT, 11), fg=TEXT, bg=BG).pack(padx=20, pady=20)
            return
        self.analyze(frames, np.arange(len(frames)) / fps)

    # ------------------------------------------------------------------ 2. 분석
    def analyze(self, frames, times):
        self.clear()
        self.root.attributes("-topmost", False)
        box = tk.Frame(self.body, bg=PANEL_BG, padx=20, pady=16)
        box.pack(padx=12, pady=12)
        tk.Label(box, text="분석 중", font=(KFONT, 14, "bold"), fg=TEXT, bg=PANEL_BG).pack(anchor="w")
        tk.Label(box, text=f"장면 {len(frames)}장에서 관절 17개(포즈 모델)와 공(농구공 모델)을 찾고 있어요",
                 font=(KFONT, 9), fg=DIM, bg=PANEL_BG).pack(anchor="w", pady=(2, 10))
        bar = tk.Canvas(box, width=420, height=14, bg="#10131c", highlightthickness=0)
        bar.pack()
        label = tk.Label(box, font=("Consolas", 10), fg=TEXT, bg=PANEL_BG)
        label.pack(anchor="w", pady=(6, 0))
        state = {"done": 0, "n": len(frames), "result": None, "error": None, "t0": time.time()}

        def progress(i, n):
            state["done"] = i

        def work():
            try:
                state["result"] = ShotAnalysis(frames, times, self.pose_model, self.ball_model, progress=progress)
            except Exception as e:                       # 화면에 이유를 보여 주려고
                state["error"] = e

        threading.Thread(target=work, daemon=True).start()

        def poll():
            d, n = state["done"], state["n"]
            bar.delete("all")
            bar.create_rectangle(0, 0, 420 * d / n, 14, fill="#3d5afe", outline="")
            spent = time.time() - state["t0"]
            eta = spent / d * (n - d) if d else 0
            label.config(text=f"{d}/{n}장  ({spent:.0f}초 지남, 약 {eta:.0f}초 남음)")
            if state["error"]:
                label.config(text=f"분석 중 문제가 생겼어요: {state['error']}")
            elif state["result"] is not None:
                self.analysis = state["result"]
                self.show_viewer()
            else:
                self.root.after(200, poll)
        poll()

    # ------------------------------------------------------------------ 3. 다시 보기
    def show_viewer(self):
        self.clear()
        a = self.analysis
        self.i = a.release if a.release is not None else 0
        self.playing = False
        self.play_speed = tk.DoubleVar(value=0.5)
        self.trail_on = {name: tk.BooleanVar(value=name in ("공", "손목", "고관절", "무릎")) for name, _, _ in TRAILS}
        self.picking = False

        left = tk.Frame(self.body, bg=BG)
        left.grid(row=0, column=0, padx=(12, 6), pady=12, sticky="n")
        self.view = tk.Canvas(left, width=VIEW_W, height=VIEW_H, bg="#000000", highlightthickness=0)
        self.view.pack()
        self.view.bind("<Button-1>", self.on_view_click)
        self.slider = tk.Scale(left, from_=0, to=len(a.frames) - 1, orient="horizontal", length=VIEW_W, bg=BG,
                               fg=TEXT, troughcolor=BUTTON_BG, highlightthickness=0, showvalue=False,
                               command=lambda v: self.goto(int(float(v)), from_slider=True))
        self.slider.pack(pady=(4, 0))
        self.graph = tk.Canvas(left, width=VIEW_W, height=GRAPH_H, bg="#10131c", highlightthickness=0)
        self.graph.pack(pady=(6, 0))
        self.graph.bind("<Button-1>", self.on_graph_click)

        p = tk.Frame(self.body, bg=PANEL_BG, padx=14, pady=12)
        p.grid(row=0, column=1, padx=(6, 12), pady=12, sticky="ns")
        tk.Label(p, text="슈팅 분석", font=(KFONT, 15, "bold"), fg=TEXT, bg=PANEL_BG).pack(anchor="w")
        self.info = tk.Label(p, font=(KFONT, 9), fg=DIM, bg=PANEL_BG, justify="left", wraplength=250)
        self.info.pack(anchor="w", pady=(2, 8))
        self.summary = tk.Label(p, font=(KFONT, 10), fg=TEXT, bg=PANEL_BG, justify="left")
        self.summary.pack(anchor="w")
        self.now_label = tk.Label(p, font=("Consolas", 10), fg="#ffd23f", bg=PANEL_BG, justify="left")
        self.now_label.pack(anchor="w", pady=(10, 0))

        tk.Label(p, text="지나간 길 보기", font=(KFONT, 9), fg=DIM, bg=PANEL_BG).pack(anchor="w", pady=(12, 2))
        grid = tk.Frame(p, bg=PANEL_BG)
        grid.pack(anchor="w")
        for n, (name, _, rgb) in enumerate(TRAILS):
            tk.Checkbutton(grid, text=name, variable=self.trail_on[name], font=(KFONT, 9), fg="#%02x%02x%02x" % rgb,
                           bg=PANEL_BG, selectcolor=BUTTON_BG, activebackground=PANEL_BG,
                           command=self.render).grid(row=n // 3, column=n % 3, sticky="w", padx=(0, 6))

        tk.Label(p, text="재생 속도", font=(KFONT, 9), fg=DIM, bg=PANEL_BG).pack(anchor="w", pady=(10, 2))
        row = tk.Frame(p, bg=PANEL_BG)
        row.pack(anchor="w")
        for v in (0.1, 0.25, 0.5, 1.0):
            tk.Radiobutton(row, text=f"{v:g}배", value=v, variable=self.play_speed, indicatoron=0, font=(KFONT, 9),
                           fg=TEXT, bg=BUTTON_BG, selectcolor="#3d5afe", activebackground=BUTTON_BG,
                           activeforeground=TEXT, relief="flat", padx=6, pady=2).pack(side="left", padx=(0, 3))

        for text, cmd in (("▶ 재생 / 멈춤 (Space)", self.toggle_play), ("◀ 한 장면 (←)   ▶ 한 장면 (→)", None),
                          ("릴리스 순간으로 (R)", lambda: self.goto(a.release)),
                          ("무릎 가장 굽힌 순간으로 (D)", lambda: self.goto(a.dip)),
                          ("슈터 다시 고르기 (화면에서 사람 클릭)", self.start_pick),
                          ("영상으로 저장 (MP4)", self.export), ("새로 녹화", self.show_setup)):
            if cmd is None:
                row = tk.Frame(p, bg=PANEL_BG)
                row.pack(fill="x", pady=(6, 0))
                btn(row, "◀ 한 장면", lambda: self.goto(self.i - 1)).pack(side="left", expand=True, fill="x", padx=(0, 3))
                btn(row, "한 장면 ▶", lambda: self.goto(self.i + 1)).pack(side="left", expand=True, fill="x", padx=(3, 0))
            else:
                btn(p, text, cmd).pack(fill="x", pady=(6, 0))
        self.msg = tk.Label(p, font=(KFONT, 9), fg="#ffd23f", bg=PANEL_BG, wraplength=250, justify="left")
        self.msg.pack(anchor="w", pady=(10, 0))

        self.root.bind("<space>", lambda e: self.toggle_play())
        self.root.bind("<Left>", lambda e: self.goto(self.i - 1))
        self.root.bind("<Right>", lambda e: self.goto(self.i + 1))
        self.root.bind("<r>", lambda e: self.goto(a.release))
        self.root.bind("<d>", lambda e: self.goto(a.dip))
        self.refresh_text()
        self.goto(self.i)

    def refresh_text(self):
        a = self.analysis
        fps = (len(a.times) - 1) / (a.times[-1] - a.times[0]) if len(a.times) > 1 and a.times[-1] > a.times[0] else 0
        self.info.config(text=f"장면 {len(a.frames)}장 (실제 시간 기준 초당 {fps:.0f}장). 사람 {len(a.tracks)}명 중 "
                              f"슈터를 골랐어요. 다리는 {a.leg_side}, 슈팅 팔은 {a.arm_side} (화면 기준).")
        lines = [f"{k:<14} {v}" for k, v in a.summary.items()] or ["관절을 충분히 못 찾았어요"]
        self.summary.config(text="\n".join(lines))

    # ------------------------------------------------------------------ 이동, 재생
    def goto(self, i, from_slider=False):
        if i is None or self.analysis is None:
            return
        self.i = int(np.clip(i, 0, len(self.analysis.frames) - 1))
        if not from_slider:
            self.slider.set(self.i)
        self.render()

    def toggle_play(self):
        self.playing = not self.playing
        if self.playing:
            if self.i >= len(self.analysis.frames) - 1:
                self.i = 0
            self.play_step()

    def play_step(self):
        if not self.playing:
            return
        a = self.analysis
        if self.i >= len(a.frames) - 1:
            self.playing = False
            return
        dt = (a.times[self.i + 1] - a.times[self.i]) / self.play_speed.get()
        self.goto(self.i + 1)
        self.root.after(max(10, int(dt * 1000)), self.play_step)

    # ------------------------------------------------------------------ 슈터 다시 고르기
    def start_pick(self):
        self.picking = True
        self.msg.config(text="화면에서 슈터를 클릭하세요")

    def on_view_click(self, e):
        if not self.picking:
            return
        x, y = (e.x - self.offset[0]) / self.scale, (e.y - self.offset[1]) / self.scale
        tid = self.analysis.shooter_at(self.i, x, y)
        self.picking = False
        if tid is None:
            self.msg.config(text="그 위치에서 사람을 못 찾았어요. 다시 눌러 주세요")
            return
        self.analysis.choose_shooter(tid)
        self.msg.config(text="슈터를 바꿨어요")
        self.refresh_text()
        self.render()

    # ------------------------------------------------------------------ 그리기
    def render_image(self, i, width=VIEW_W, height=VIEW_H):
        """장면 i에 뼈대, 궤적, 각도를 그린 그림 (다시 보기와 영상 저장이 같이 써요)"""
        a = self.analysis
        frame = a.frames[i][:, :, ::-1]
        h, w = frame.shape[:2]
        s = min(width / w, height / h)
        img = Image.fromarray(frame).resize((int(w * s), int(h * s)), Image.BILINEAR)
        d = ImageDraw.Draw(img, "RGBA")
        P = lambda pt: (pt[0] * s, pt[1] * s)                         # noqa: E731

        # 다른 사람은 흐린 뼈대
        for tid, frames in a.tracks.items():
            p = frames.get(i)
            if p is None or tid == a.shooter:
                continue
            k = p["kpts"]
            for j0, j1 in BONES:
                if k[j0, 2] > 0.3 and k[j1, 2] > 0.3:
                    d.line([P(k[j0]), P(k[j1])], fill=(200, 200, 200, 90), width=2)

        # 궤적 (카메라 움직임 보정)
        L, A = SIDE[a.leg_side], SIDE[a.arm_side]
        for name, joint, rgb in TRAILS:
            if not self.trail_on[name].get():
                continue
            j = "ball" if joint == "ball" else (A if joint in ("wrist", "elbow", "shoulder") else L)[joint]
            pts = [P(p) for p in a.trail(j, i, i)]
            for n in range(1, len(pts)):
                alpha = int(80 + 175 * n / len(pts))
                d.line([pts[n - 1], pts[n]], fill=rgb + (alpha,), width=4 if joint == "ball" else 3)

        # 릴리스 뒤 공의 포물선 (실제로 찾은 공 위치로 맞춤)
        if a.release is not None and i >= a.release:
            seen = [f for f in range(a.release + 1, len(a.frames)) if a.ball_seen[f]]
            if len(seen) >= 3:
                bg = a.ball[seen] - a.cam[seen]
                t = a.times[seen]
                fx, fy = np.polyfit(t, bg[:, 0], 1), np.polyfit(t, bg[:, 1], 2)
                ts = np.linspace(a.times[a.release], a.times[seen[-1]], 30)
                arc = [P((np.polyval(fx, tt) + a.cam[i][0], np.polyval(fy, tt) + a.cam[i][1])) for tt in ts]
                for n in range(0, len(arc) - 1, 2):
                    d.line([arc[n], arc[n + 1]], fill=(255, 150, 60, 200), width=2)

        # 슈터 뼈대와 관절
        if a.kpts is not None:
            k = a.kpts[i]
            for j0, j1 in BONES:
                if np.all(np.isfinite(k[[j0, j1]])):
                    d.line([P(k[j0]), P(k[j1])], fill=(255, 255, 255, 230), width=3)
            for j in range(17):
                if np.all(np.isfinite(k[j])):
                    x, y = P(k[j])
                    d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(255, 255, 255), outline=(20, 20, 20))
            for name, joint, side in (("무릎", "knee", L), ("고관절", "hip", L), ("팔꿈치", "elbow", A)):
                v = a.angles[name][i]
                pt = k[side[joint]]
                if np.isfinite(v) and np.all(np.isfinite(pt)):
                    x, y = P(pt)
                    text = f"{name} {v:.0f}°"
                    tw = d.textlength(text, font=self.small_font)
                    d.rectangle([x + 8, y - 9, x + 14 + tw, y + 9], fill=(15, 18, 27, 200))
                    d.text((x + 11, y - 8), text, fill=ANGLE_COLORS[name], font=self.small_font)

        # 공
        if np.all(np.isfinite(a.ball[i])):
            x, y = P(a.ball[i])
            r = max(6, (a.ball_size[i] if np.isfinite(a.ball_size[i]) else 20) * s / 2)
            d.ellipse([x - r, y - r, x + r, y + r], outline=(255, 150, 60), width=3 if a.ball_seen[i] else 1)

        # 위 왼쪽: 시간과 순간 표시
        tag = "  ◆ 릴리스" if i == a.release else "  ▼ 가장 굽힘" if i == a.dip else ""
        d.rectangle([0, 0, 260, 26], fill=(15, 18, 27, 200))
        d.text((8, 4), f"{a.times[i] - a.times[0]:.2f}초  ({i + 1}/{len(a.frames)}){tag}", fill=(255, 210, 63),
               font=self.small_font)
        return img

    def render(self):
        if self.analysis is None:
            return
        img = self.render_image(self.i)
        a = self.analysis
        self.scale = img.width / a.frames[0].shape[1]
        self.offset = ((VIEW_W - img.width) / 2, (VIEW_H - img.height) / 2)
        self.photo = ImageTk.PhotoImage(img)
        self.view.delete("all")
        self.view.create_image(VIEW_W / 2, VIEW_H / 2, image=self.photo)
        self.draw_graph()
        vals = [f"{k:<10}{v[self.i]:6.0f}°" for k, v in a.angles.items() if np.isfinite(v[self.i])]
        self.now_label.config(text="지금 장면\n" + ("\n".join(vals) if vals else "(관절 안 보임)"))

    def draw_graph(self):
        g, a = self.graph, self.analysis
        g.delete("all")
        pad_l, pad_r, pad_t, pad_b = 40, 12, 14, 22
        W, H = VIEW_W - pad_l - pad_r, GRAPH_H - pad_t - pad_b
        t0, t1 = a.times[0], a.times[-1] if a.times[-1] > a.times[0] else a.times[0] + 1
        X = lambda t: pad_l + (t - t0) / (t1 - t0) * W                # noqa: E731
        Y = lambda v: pad_t + (1 - v / 180) * H                        # noqa: E731
        for v in (0, 45, 90, 135, 180):
            g.create_line(pad_l, Y(v), pad_l + W, Y(v), fill="#262b3d")
            g.create_text(pad_l - 6, Y(v), text=f"{v}°", anchor="e", fill=DIM, font=("Consolas", 8))
        for f, color, label in ((a.dip, "#5a96ff", "가장 굽힘"), (a.release, "#ff963c", "릴리스")):
            if f is not None:
                g.create_line(X(a.times[f]), pad_t, X(a.times[f]), pad_t + H, fill=color, dash=(4, 3))
                g.create_text(X(a.times[f]) + 3, pad_t + H + 10, text=label, anchor="w", fill=color, font=(KFONT, 8))
        lx = pad_l + 6
        for name, series in a.angles.items():
            pts = []
            for t, v in zip(a.times, series):
                if np.isfinite(v):
                    pts += [X(t), Y(v)]
                elif len(pts) >= 4:
                    g.create_line(*pts, fill=ANGLE_COLORS[name], width=2)
                    pts = []
                else:
                    pts = []
            if len(pts) >= 4:
                g.create_line(*pts, fill=ANGLE_COLORS[name], width=2)
            g.create_text(lx, pad_t - 2, text=f"■ {name}", anchor="w", fill=ANGLE_COLORS[name], font=(KFONT, 8))
            lx += 14 + 9 * len(name) + 40
        x = X(a.times[self.i])
        g.create_line(x, pad_t, x, pad_t + H, fill="#ffd23f", width=2)

    def on_graph_click(self, e):
        a = self.analysis
        t0, t1 = a.times[0], max(a.times[-1], a.times[0] + 1e-6)
        t = t0 + (e.x - 40) / (VIEW_W - 52) * (t1 - t0)
        self.goto(int(np.argmin(np.abs(a.times - t))))

    # ------------------------------------------------------------------ 저장
    def export(self):
        a = self.analysis
        out_dir = HERE / "shots"
        out_dir.mkdir(exist_ok=True)
        path = out_dir / time.strftime("shot_%Y%m%d_%H%M%S.mp4")
        first = self.render_image(0, 1280, 720)
        fps = (len(a.times) - 1) / (a.times[-1] - a.times[0]) if a.times[-1] > a.times[0] else 30
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), max(1.0, fps * 0.5),
                                 (first.width, first.height))
        for i in range(len(a.frames)):
            img = first if i == 0 else self.render_image(i, 1280, 720)
            writer.write(cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR))
        writer.release()
        self.msg.config(text=f"저장했어요 (0.5배 속도): {path.relative_to(HERE)}")


def main():
    ap = argparse.ArgumentParser(description="슈팅 자세 분석기")
    ap.add_argument("--video", default=None, help="분석할 영상 파일 (없으면 유튜브 화면 녹화)")
    ap.add_argument("--pose", default="yolo26s-pose.pt", help="포즈 모델")
    ap.add_argument("--ball", default=None, help="농구공 모델 (기본: brains/basketball_v2.pt)")
    args = ap.parse_args()
    ball = args.ball or next(str(HERE / "brains" / n) for n in ("basketball_v2.pt", "basketball.pt")
                             if (HERE / "brains" / n).exists())
    pose_model, ball_model = YOLO(args.pose), YOLO(ball)
    root = tk.Tk()
    App(root, pose_model, ball_model, args.video)
    root.mainloop()


if __name__ == "__main__":
    main()
