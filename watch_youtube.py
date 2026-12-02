"""
watch_youtube.py: 유튜브 화면에서 농구공 찾기

    python watch_youtube.py               # 학습한 뇌로 찾기 (basketball_v2.pt가 있으면 그걸, 없으면 basketball.pt)
    python watch_youtube.py --model brains/basketball.pt   # 뇌를 직접 골라서 비교
    python watch_youtube.py --model coco  # 비교용: 전이 학습 전 YOLO ('스포츠 공'으로 찾기)
    python watch_youtube.py --preview     # 영상 위에 그리지 않고, 따로 미리보기 창에 보여 주기

1. 실행하면 화면이 살짝 어두워져요. 유튜브 영상 부분을 마우스로 드래그해서 고르세요.
2. 영상 위에 바로 공 박스(주황)와 지나간 길이 그려져요. 영상 크기를 줄일 필요가 없어요.
   - 박스 그림은 마우스 클릭을 통과시켜서, 유튜브 재생/멈춤을 그대로 누를 수 있어요.
   - 이 프로그램의 창들은 화면 캡처에 안 찍히게 해 뒀어요. 그래서 영상 위에 겹쳐도 괜찮아요.
3. 작은 조절 창에서 해상도, 확신도 기준을 바꾸거나 영역을 다시 고를 수 있어요.
4. '경기 공 따라가기'를 켜 두면 (기본) 앞뒤 장면을 같이 봐요 (game_ball.py).
   - 카메라 움직임을 빼고 1.5초 넘게 안 움직인 공은 '멈춘 공(예비공?)'으로 회색 표시
   - 움직이는 공 하나를 '경기 공'으로 정해서 계속 따라가기
   - 슛할 때 흐려지거나 가려져서 놓치면, 직전 움직임으로 0.8초까지 '추정' 위치를 점선으로 표시

영상을 내려받지 않고 화면을 찍어서 보는 거라, 브라우저에서 재생되는 어떤 영상이든 돼요.
"""

import argparse
import collections
import ctypes
import pathlib
import time
import tkinter as tk

import mss
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk
from ultralytics import YOLO

from game_ball import CameraMotion, GameBallTracker

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)   # 화면 좌표를 실제 픽셀 단위로 (확대 배율 무시)
except Exception:
    pass

HERE = pathlib.Path(__file__).resolve().parent
KFONT = "Malgun Gothic"
BG, PANEL_BG, TEXT, DIM = "#0f121b", "#171b28", "#e8ebf5", "#8a91a8"
BUTTON_BG, ORANGE, ORANGE_HEX = "#262b3d", (255, 150, 60), "#ff963c"
CLEAR = "#010203"                  # 오버레이에서 투명하게 뚫릴 색
VIEW_W, VIEW_H = 720, 480          # 미리보기 창 최대 크기
COCO_SPORTS_BALL = 32              # COCO 80종류 중 '스포츠 공'의 번호
TRACK_CONF = 0.15                  # 경기 공 따라가기: 흐린 공도 이어 붙이려고 낮은 확신도까지 후보로 받아요

# 그림 종류별 모양: 경기 공(진한 주황), 추정 위치(점선), 움직이는 다른 공(연한 주황), 멈춘 공(회색)
STYLES = {
    "game": {"color": ORANGE_HEX, "width": 4},
    "pred": {"color": ORANGE_HEX, "width": 3},
    "other": {"color": "#ffd08a", "width": 2},
    "still": {"color": "#9aa3b8", "width": 2},
}


def label_text(item):
    conf = item.get("conf")
    return {"game": f"경기 공 {conf * 100:.0f}%" if conf is not None else "경기 공",
            "pred": "경기 공 (추정)",
            "other": f"공? {conf * 100:.0f}%" if conf is not None else "공?",
            "still": "멈춘 공 (예비공?)"}[item["kind"]]


# ---------------------------------------------------------------------- 윈도우 창 설정
def window_handle(widget):
    widget.update_idletasks()
    return ctypes.windll.user32.GetParent(widget.winfo_id()) or widget.winfo_id()


def hide_from_capture(widget):
    """이 창을 화면 캡처에서 빼요 (윈도우 10 2004 이상). 화면에는 보이지만 mss로 찍으면 안 찍혀요."""
    WDA_EXCLUDEFROMCAPTURE = 0x11
    return bool(ctypes.windll.user32.SetWindowDisplayAffinity(window_handle(widget), WDA_EXCLUDEFROMCAPTURE))


def make_click_through(widget):
    """마우스 클릭이 이 창을 통과해서 아래(유튜브)로 가게 해요. 작업 표시줄에도 안 보이게 해요."""
    GWL_EXSTYLE, WS_EX_LAYERED, WS_EX_TRANSPARENT, WS_EX_TOOLWINDOW = -20, 0x80000, 0x20, 0x80
    hwnd = window_handle(widget)
    style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
    ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW)


def load_font(size):
    for name in ("malgunbd.ttf", "malgun.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------- 영역 고르기
def pick_region(root):
    """화면 전체를 살짝 어둡게 덮고, 드래그한 네모의 (왼쪽, 위, 너비, 높이)를 돌려줘요."""
    sel = tk.Toplevel(root)
    sel.attributes("-fullscreen", True)
    sel.attributes("-alpha", 0.35)
    sel.attributes("-topmost", True)
    sel.configure(bg="black", cursor="crosshair")
    c = tk.Canvas(sel, bg="black", highlightthickness=0)
    c.pack(fill="both", expand=True)
    sel.update()
    c.create_text(sel.winfo_width() / 2, 70, text="유튜브 영상 부분을 드래그해서 고르세요   (Esc: 취소)",
                  fill="white", font=(KFONT, 22, "bold"))
    state = {}

    def press(e):
        state["start"] = (e.x_root, e.y_root, e.x, e.y)
        state["rect"] = c.create_rectangle(e.x, e.y, e.x, e.y, outline=ORANGE_HEX, width=3)

    def drag(e):
        if "rect" in state:
            _, _, x0, y0 = state["start"]
            c.coords(state["rect"], x0, y0, e.x, e.y)

    def release(e):
        if "start" not in state:
            return
        rx0, ry0, _, _ = state["start"]
        left, top = min(rx0, e.x_root), min(ry0, e.y_root)
        w, h = abs(e.x_root - rx0), abs(e.y_root - ry0)
        if w > 60 and h > 60:
            state["box"] = (left, top, w, h)
        sel.destroy()

    c.bind("<ButtonPress-1>", press)
    c.bind("<B1-Motion>", drag)
    c.bind("<ButtonRelease-1>", release)
    sel.bind("<Escape>", lambda e: sel.destroy())
    sel.focus_force()
    root.wait_window(sel)
    return state.get("box")


# ---------------------------------------------------------------------- 영상 위에 그리는 투명 창
class Overlay:
    def __init__(self, root, region):
        self.win = tk.Toplevel(root)
        self.win.overrideredirect(True)                 # 제목 표시줄 없이
        self.win.attributes("-topmost", True)
        self.win.attributes("-transparentcolor", CLEAR)  # 이 색은 투명하게 뚫려요
        self.win.configure(bg=CLEAR)
        self.canvas = tk.Canvas(self.win, bg=CLEAR, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.move(region)
        make_click_through(self.win)
        self.hidden_ok = hide_from_capture(self.win)

    def move(self, region):
        left, top, w, h = region
        self.win.geometry(f"{w}x{h}+{left}+{top}")
        self.canvas.config(width=w, height=h)
        self.canvas.delete("all")
        # 고른 영역 테두리 (얇은 점선)
        self.canvas.create_rectangle(1, 1, w - 2, h - 2, outline="#3d5afe", width=2, dash=(6, 6), tags="frame")

    def draw(self, items, trail):
        """items: [{'kind': game/pred/other/still, 'box': (x0,y0,x1,y1), 'conf': 확신도}] (영역 안 좌표)"""
        c = self.canvas
        c.delete("ball")
        if len(trail) > 1:
            for i in range(1, len(trail)):                # 최근일수록 굵게
                t = i / len(trail)
                c.create_line(*trail[i - 1], *trail[i], fill=ORANGE_HEX, width=max(1, int(1 + 5 * t)),
                              capstyle="round", tags="ball")
        for it in items:
            x0, y0, x1, y1 = it["box"]
            style = STYLES[it["kind"]]
            if it["kind"] == "pred":
                c.create_oval(x0 - 4, y0 - 4, x1 + 4, y1 + 4, outline=style["color"], width=3, dash=(5, 4),
                              tags="ball")
            else:
                c.create_rectangle(x0 - 3, y0 - 3, x1 + 3, y1 + 3, outline=style["color"], width=style["width"],
                                   tags="ball")
            ty = y0 - 26 if y0 > 30 else y1 + 6
            label = c.create_text(x0, ty, text=f" {label_text(it)} ", anchor="nw", fill="#141414",
                                  font=(KFONT, 11 if it["kind"] == "game" else 9, "bold"), tags="ball")
            c.create_rectangle(*c.bbox(label), fill=style["color"], outline=style["color"], tags="ball")
            c.tag_raise(label)

    def show(self, visible):
        (self.win.deiconify if visible else self.win.withdraw)()

    def destroy(self):
        self.win.destroy()


# ---------------------------------------------------------------------- 조절 창 + 탐지 반복
class App:
    def __init__(self, root, model, classes, model_label, region, imgsz=960, preview=False):
        self.root, self.model, self.classes = root, model, classes
        self.region = region
        self.preview = preview
        self.imgsz = tk.IntVar(value=imgsz)
        self.sct = mss.mss()
        self.paused = False
        self.trail = collections.deque(maxlen=45)      # 최근 공 위치 (영역 안 좌표, 경기 공 모드를 끈 경우)
        self.last_seen = 0.0
        self.camera = CameraMotion()                   # 카메라가 얼마나 돌았는지
        self.tracker = GameBallTracker()               # 경기 공 고르기 + 놓쳤을 때 추정
        self.game_state = "없음"
        self.fps = 0.0
        self.font = load_font(16)

        root.title("농구공 탐지기")
        root.configure(bg=BG)
        root.resizable(False, False)
        root.attributes("-topmost", True)
        if preview:
            self.view = tk.Label(root, bg="#000000")
            self.view.grid(row=0, column=0, padx=(12, 6), pady=12)

        p = tk.Frame(root, bg=PANEL_BG, padx=14, pady=12)
        p.grid(row=0, column=1, padx=(6, 12) if preview else 0, pady=12 if preview else 0, sticky="ns")
        tk.Label(p, text="농구공 탐지기", font=(KFONT, 15, "bold"), fg=TEXT, bg=PANEL_BG).pack(anchor="w")
        tk.Label(p, text=model_label, font=(KFONT, 9), fg=DIM, bg=PANEL_BG, wraplength=220,
                 justify="left").pack(anchor="w", pady=(2, 10))
        self.stats = tk.Label(p, font=("Consolas", 10), fg=TEXT, bg=PANEL_BG, justify="left")
        self.stats.pack(anchor="w")

        tk.Label(p, text="찾는 해상도 (높일수록 작은 공을 잘 찾지만 느려져요)", font=(KFONT, 9), fg=DIM,
                 bg=PANEL_BG, wraplength=220, justify="left").pack(anchor="w", pady=(14, 2))
        sizes = tk.Frame(p, bg=PANEL_BG)
        sizes.pack(anchor="w")
        for size in (640, 960, 1280, 1600):
            tk.Radiobutton(sizes, text=str(size), value=size, variable=self.imgsz, indicatoron=0,
                           font=("Consolas", 9), fg=TEXT, bg=BUTTON_BG, selectcolor="#3d5afe",
                           activebackground=BUTTON_BG, activeforeground=TEXT, relief="flat", padx=6,
                           pady=2).pack(side="left", padx=(0, 3))

        tk.Label(p, text="확신도 기준 (낮추면 더 많이 찾지만 헛것도 늘어요)", font=(KFONT, 9), fg=DIM,
                 bg=PANEL_BG, wraplength=220, justify="left").pack(anchor="w", pady=(14, 0))
        self.conf = tk.DoubleVar(value=0.3)
        tk.Scale(p, from_=0.05, to=0.9, resolution=0.05, orient="horizontal", variable=self.conf, length=220,
                 bg=PANEL_BG, fg=TEXT, troughcolor=BUTTON_BG, highlightthickness=0).pack(anchor="w")
        self.use_game = tk.BooleanVar(value=True)
        self.use_pred = tk.BooleanVar(value=True)
        self.show_others = tk.BooleanVar(value=True)
        self.show_trail = tk.BooleanVar(value=True)
        for var, text in ((self.use_game, "경기 공 따라가기 (멈춘 예비공 구분)"),
                          (self.use_pred, "안 보일 때 위치 추정"),
                          (self.show_others, "다른 공도 표시 (회색 = 멈춘 공)"),
                          (self.show_trail, "지나간 길 그리기")):
            tk.Checkbutton(p, text=text, variable=var, font=(KFONT, 9), fg=TEXT, bg=PANEL_BG,
                           selectcolor=BUTTON_BG, activebackground=PANEL_BG, activeforeground=TEXT,
                           command=self.tracker.reset if var is self.use_game else None).pack(anchor="w", pady=(4, 0))

        self.pause_button = None
        for text, cmd in (("영역 다시 고르기 (R)", self.reselect), ("멈춤 / 계속 (Space)", self.toggle_pause),
                          ("끝내기 (Esc)", self.quit)):
            b = tk.Label(p, text=text, font=(KFONT, 9), fg=TEXT, bg=BUTTON_BG, pady=5, cursor="hand2")
            b.pack(fill="x", pady=(8, 0))
            b.bind("<Button-1>", lambda e, c=cmd: c())
        self.note = tk.Label(p, font=(KFONT, 8), fg=DIM, bg=PANEL_BG, wraplength=220, justify="left")
        self.note.pack(anchor="w", pady=(12, 0))

        root.bind("<space>", lambda e: self.toggle_pause())
        root.bind("<r>", lambda e: self.reselect())
        root.bind("<Escape>", lambda e: self.quit())
        root.protocol("WM_DELETE_WINDOW", self.quit)

        root.update_idletasks()
        panel_hidden = hide_from_capture(root)           # 조절 창도 캡처에 안 찍히게
        self.overlay = None
        if not preview:
            self.overlay = Overlay(root, region)
            if self.overlay.hidden_ok and panel_hidden:
                self.note.config(text="박스는 유튜브 영상 위에 바로 그려져요. 이 창은 캡처에 안 찍히니까 "
                                      "영상 위에 둬도 괜찮아요.")
            else:
                self.note.config(text="이 윈도우는 '캡처에서 빼기'를 지원하지 않아요. 박스가 다시 찍힐 수 있어요. "
                                      "--preview 로 실행해 보세요.")
        else:
            self.note.config(text="이 창은 캡처에 안 찍혀요. 그래도 미리보기가 영상을 가리지 않게 두는 게 보기 편해요.")
        self.place_window()
        root.after(10, self.tick)

    # ------------------------------------------------------------------ 창 위치
    def place_window(self):
        """고른 영역 오른쪽에 자리가 있으면 거기, 없으면 영역 안 오른쪽 위에 놓아요 (캡처에 안 찍혀서 괜찮아요)."""
        self.root.update_idletasks()
        left, top, w, h = self.region
        win_w = self.root.winfo_reqwidth()
        screen_w = self.root.winfo_screenwidth()
        if left + w + win_w + 10 <= screen_w:
            x = left + w + 10
        elif left - win_w - 10 >= 0:
            x = left - win_w - 10
        else:
            x = left + w - win_w - 10
        self.root.geometry(f"+{int(max(0, x))}+{int(max(0, top))}")

    def reselect(self):
        self.root.withdraw()
        if self.overlay:
            self.overlay.show(False)
        box = pick_region(self.root)
        if box:
            self.region = box
            self.trail.clear()
            self.camera.reset()
            self.tracker.reset()
            if self.overlay:
                self.overlay.move(box)
        if self.overlay:
            self.overlay.show(True)
        self.root.deiconify()
        self.place_window()

    def toggle_pause(self):
        self.paused = not self.paused
        if self.paused and self.overlay:
            self.overlay.draw([], [])

    def quit(self):
        if self.overlay:
            self.overlay.destroy()
        self.root.destroy()

    # ------------------------------------------------------------------ 찍고, 찾고, 그리기
    def tick(self):
        if not self.paused:
            start = time.perf_counter()
            left, top, w, h = self.region
            shot = self.sct.grab({"left": left, "top": top, "width": w, "height": h})
            frame = np.ascontiguousarray(np.asarray(shot)[:, :, :3])       # BGRA → BGR (YOLO가 받는 순서)
            # 영역 사진을 imgsz 크기로 맞춰서 넣어요. 640이면 큰 화면이 3분의 1로 줄어서 작은 공이 몇 픽셀이 돼요.
            game_mode = self.use_game.get()
            result = self.model.predict(frame, imgsz=self.imgsz.get(),
                                        conf=min(TRACK_CONF, self.conf.get()) if game_mode else self.conf.get(),
                                        classes=self.classes, verbose=False)[0]
            infer_ms = (time.perf_counter() - start) * 1000
            boxes = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            now = time.time()

            if game_mode:
                # 맥락 보기: 카메라 움직임을 빼고, 후보들을 이어 붙여서 경기 공 하나를 골라요
                cam = self.camera.update(frame)
                items, trail = self.tracker.update(now, boxes, confs, cam, w, show_conf=self.conf.get())
                if not self.use_pred.get():
                    items = [it for it in items if it["kind"] != "pred"]
                if not self.show_others.get():
                    items = [it for it in items if it["kind"] in ("game", "pred")]
                kinds = [it["kind"] for it in items]
                self.game_state = "보임" if "game" in kinds else "추정" if "pred" in kinds else "없음"
                found = f"경기 공 {self.game_state}, 멈춘 공 {self.tracker.status()}개"
            else:
                # 예전 방식: 장면마다 따로, 확신도 기준을 넘는 공을 전부 표시
                items = [{"kind": "other", "box": b, "conf": c} for b, c in zip(boxes, confs)]
                if len(boxes):
                    x0, y0, x1, y1 = boxes[confs.argmax()]                 # 가장 확실한 공 하나로 궤적
                    self.trail.append(((x0 + x1) / 2, (y0 + y1) / 2))
                    self.last_seen = now
                elif now - self.last_seen > 0.7:                            # 한동안 안 보이면 궤적 지우기
                    self.trail.clear()
                trail = list(self.trail)
                found = f"공 {len(boxes)}개" if len(boxes) else "없음"

            trail = trail if self.show_trail.get() else []
            if self.overlay:
                self.overlay.draw(items, trail)
            else:
                self.show_preview(frame, items, trail)
            spent = time.perf_counter() - start
            self.fps = 0.7 * self.fps + 0.3 * (1 / max(spent, 1e-3)) if self.fps else 1 / max(spent, 1e-3)
            self.stats.config(text=f"초당 화면  {self.fps:5.1f}장\n찾는 시간  {infer_ms:5.0f}ms\n"
                                   f"이번 화면  {found}\n영역      {w}×{h}\n"
                                   f"줄이는 비율 {min(1.0, self.imgsz.get() / max(w, h)) * 100:3.0f}%")
        self.root.after(15, self.tick)        # 잠깐 쉬어서 버튼 클릭 같은 다른 일도 처리되게

    def show_preview(self, frame, items, trail):
        img = Image.fromarray(frame[:, :, ::-1])                            # BGR → RGB
        scale = min(VIEW_W / img.width, VIEW_H / img.height, 1.0)
        if scale < 1.0:
            img = img.resize((int(img.width * scale), int(img.height * scale)), Image.BILINEAR)
        d = ImageDraw.Draw(img)
        pts = [(x * scale, y * scale) for x, y in trail]
        for i in range(1, len(pts)):
            t = i / len(pts)
            d.line([pts[i - 1], pts[i]], fill=(255, int(150 + 80 * t), 60), width=max(1, int(1 + 4 * t)))
        for it in items:
            x0, y0, x1, y1 = np.asarray(it["box"]) * scale
            color = STYLES[it["kind"]]["color"]
            if it["kind"] == "pred":
                d.ellipse([x0, y0, x1, y1], outline=color, width=2)
            else:
                d.rectangle([x0, y0, x1, y1], outline=color, width=STYLES[it["kind"]]["width"])
            label = label_text(it)
            tw = d.textlength(label, font=self.font)
            ty = y0 - 22 if y0 > 24 else y1 + 2
            d.rectangle([x0, ty, x0 + tw + 8, ty + 20], fill=color)
            d.text((x0 + 4, ty + 1), label, fill=(20, 20, 20), font=self.font)
        self.photo = ImageTk.PhotoImage(img)
        self.view.config(image=self.photo)


def main():
    ap = argparse.ArgumentParser(description="유튜브 화면에서 농구공 찾기")
    ap.add_argument("--model", default=None,
                    help="뇌 파일(.pt) 경로, 또는 coco (전이 학습 전 YOLO). 기본: brains/basketball.pt")
    ap.add_argument("--region", default=None, help="영역을 바로 지정: 왼쪽,위,너비,높이 (픽셀)")
    ap.add_argument("--imgsz", type=int, default=960,
                    help="찾는 해상도 (640, 960, 1280, 1600). v2 뇌는 960으로 학습해서 960이 가장 빠르고 정확해요")
    ap.add_argument("--preview", action="store_true", help="영상 위에 그리지 않고 미리보기 창에 보여 주기")
    args = ap.parse_args()

    # 가장 최근에 학습한 뇌를 먼저 써요 (v2: 중계 화면까지 합쳐서 960으로 재학습한 것)
    brain = next((HERE / "brains" / n for n in ("basketball_v2.pt", "basketball.pt")
                  if (HERE / "brains" / n).exists()), HERE / "brains" / "basketball.pt")
    if args.model == "coco" or (args.model is None and not brain.exists()):
        if args.model is None:
            print("brains/basketball.pt가 없어서, 전이 학습 전 YOLO로 '스포츠 공'을 찾을게요.")
        model, classes = YOLO("yolo26n.pt"), [COCO_SPORTS_BALL]
        label = "전이 학습 전 YOLO26n\n(COCO 80종류 중 '스포츠 공'만 찾기)"
    else:
        path = pathlib.Path(args.model) if args.model else brain
        model, classes = YOLO(str(path)), None
        label = f"전이 학습한 뇌: {path.name}"

    root = tk.Tk()
    root.withdraw()
    region = tuple(int(v) for v in args.region.split(",")) if args.region else pick_region(root)
    if not region:
        print("영역을 고르지 않아서 끝낼게요.")
        root.destroy()
        return
    root.deiconify()
    App(root, model, classes, label, region, args.imgsz, args.preview)
    root.mainloop()


if __name__ == "__main__":
    main()
