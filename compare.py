"""
compare.py: 뇌 여러 개를 같은 시험 사진으로 채점해서 나란히 비교해요.

    python compare.py --data datasets/merged --models brains/basketball.pt brains/basketball_v2.pt --imgsz 960

merge_datasets.py가 만든 data_d0.yaml, data_d1.yaml(데이터셋별 시험)과 data.yaml(전체 시험)로 채점해요.
"""

import argparse
import pathlib

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser(description="뇌 여러 개를 시험 사진으로 비교")
    ap.add_argument("--data", default="datasets/merged", help="merge_datasets.py로 합친 폴더")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--imgsz", type=int, nargs="+", default=[960])
    args = ap.parse_args()

    data_dir = pathlib.Path(args.data)
    sets = sorted(data_dir.glob("data_d*.yaml")) + [data_dir / "data.yaml"]
    rows = []
    for model_path in args.models:
        model = YOLO(model_path)
        for imgsz in args.imgsz:
            for data in sets:
                m = model.val(data=str(data), split="test", imgsz=imgsz, single_cls=True, plots=False,
                              verbose=False)
                name = "전체" if data.name == "data.yaml" else data.stem.replace("data_", "")
                rows.append((pathlib.Path(model_path).name, imgsz, name, m.box.mp, m.box.mr, m.box.map50, m.box.map))

    print("\n=== 시험 사진 채점 비교 ===")
    print(f"{'뇌':<20} {'해상도':>6} {'시험 세트':<8} {'정밀도':>7} {'재현율':>7} {'mAP50':>7} {'mAP50-95':>9}")
    for model, imgsz, name, p, r, m50, m in rows:
        print(f"{model:<20} {imgsz:>6} {name:<8} {p * 100:>6.1f}% {r * 100:>6.1f}% {m50 * 100:>6.1f}% {m * 100:>8.1f}%")


if __name__ == "__main__":
    main()
