"""
train.py: 농구공 탐지 YOLO 전이 학습 (Colab GPU 또는 내 컴퓨터)

    python train.py --data 데이터폴더/data.yaml
    python train.py --data 데이터폴더/data.yaml --epochs 80 --model yolo26s.pt

미리 학습된 YOLO(COCO 사진 12만 장으로 사람, 자동차, 공 등 80종류를 배운 모델)를 가져와서
농구공 사진으로 조금 더 학습시켜요. 이걸 전이 학습(파인튜닝)이라고 해요.
처음부터 배우는 것보다 훨씬 적은 사진과 시간으로 잘 배워요.

다 배우면 brains/basketball.pt 로 복사하고, 시험 사진으로 채점한 결과를 보여 줘요.
"""

import argparse
import pathlib
import shutil

from ultralytics import YOLO

HERE = pathlib.Path(__file__).resolve().parent


def load_pretrained(name):
    """미리 학습된 YOLO를 불러와요. 처음엔 자동으로 내려받아요 (작은 모델 약 5MB)."""
    try:
        return YOLO(name)
    except Exception as e:                       # 이름이 없는 버전이면 한 세대 전 모델로
        print(f"{name}을 못 불러와서 yolo11n.pt로 대신해요 ({e})")
        return YOLO("yolo11n.pt")


def fix_data_yaml(path):
    """
    Roboflow에서 받은 data.yaml은 폴더 경로가 '../train/images'처럼 되어 있어서
    실행하는 위치에 따라 못 찾을 때가 있어요. 데이터 폴더 기준 경로로 고친 사본을 만들어요.
    """
    import yaml
    path = pathlib.Path(path).resolve()
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = path.parent
    data["path"] = str(root)
    for split, folder in (("train", "train"), ("val", "valid"), ("test", "test")):
        if (root / folder / "images").exists():
            data[split] = f"{folder}/images"
    fixed = root / "data_fixed.yaml"
    fixed.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return str(fixed)


def main():
    ap = argparse.ArgumentParser(description="농구공 탐지 YOLO 전이 학습")
    ap.add_argument("--data", required=True, help="YOLO 형식 데이터셋의 data.yaml 경로")
    ap.add_argument("--model", default="yolo26n.pt", help="시작할 모델: n(작고 빠름), s, m(크고 정확함)")
    ap.add_argument("--epochs", type=int, default=60, help="학습 사진 전체를 몇 바퀴 볼지")
    ap.add_argument("--imgsz", type=int, default=640, help="학습할 때 사진 크기 (작은 공은 클수록 잘 보여요)")
    ap.add_argument("--batch", type=int, default=-1, help="한 번에 볼 사진 수 (-1 = GPU 메모리에 맞춰 자동)")
    ap.add_argument("--patience", type=int, default=15, help="검증 점수가 몇 바퀴 동안 안 오르면 일찍 멈출지")
    ap.add_argument("--name", default="basketball", help="결과 이름: brains/<name>.pt 로 저장")
    args = ap.parse_args()

    data = fix_data_yaml(args.data)
    model = load_pretrained(args.model)
    # YOLO가 학습할 때 알아서 해 주는 것:
    #   데이터 증강(색, 크기, 위치, 좌우 뒤집기, 4장 이어 붙이기), 학습률 조절, 바퀴마다 검증 채점
    # patience=15: 15바퀴 동안 검증 점수가 안 오르면 일찍 멈춰요 (과적합 방지)
    # single_cls=True: 데이터셋에 'ball'과 'basketball' 두 이름이 섞여 있어서, 전부 '공' 하나로 합쳐요
    model.train(data=data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, single_cls=True,
                patience=args.patience, project=str(HERE / "runs"), name=args.name, exist_ok=True)

    best = pathlib.Path(model.trainer.save_dir) / "weights" / "best.pt"
    (HERE / "brains").mkdir(exist_ok=True)
    brain = HERE / "brains" / f"{args.name}.pt"
    shutil.copy(best, brain)

    # 학습에도, 검증에도 안 쓴 시험 사진으로 마지막 채점
    m = YOLO(best).val(data=data, split="test", imgsz=args.imgsz, single_cls=True)
    print("\n=== 시험 결과 ===")
    print(f"정밀도 (공이라고 한 것 중 진짜 공)       {m.box.mp * 100:.1f}%")
    print(f"재현율 (진짜 공 중 찾아낸 것)            {m.box.mr * 100:.1f}%")
    print(f"mAP50  (박스가 절반 이상 겹치면 정답)     {m.box.map50 * 100:.1f}%")
    print(f"mAP50-95 (박스 위치까지 엄격하게)        {m.box.map * 100:.1f}%")
    print(f"\n다 배운 뇌: {brain}")


if __name__ == "__main__":
    main()
