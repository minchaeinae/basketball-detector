"""
merge_datasets.py: Roboflow에서 받은 YOLO 데이터셋 여러 개를 '공' 한 종류로 합쳐요.

    python merge_datasets.py --out datasets/merged 데이터셋폴더1 데이터셋폴더2 ...

- 데이터셋마다 data.yaml의 종류 이름을 읽어서, 이름에 'ball'이 들어간 것(ball, basketball, Ball)만
  0번 '공'으로 남겨요. 나머지(Player, Referee 등)는 라벨을 지워요.
  → 라벨이 지워진 선수, 심판, 관중 머리는 '공이 아닌 것'으로 학습돼요.
- 사진 이름 앞에 d0_, d1_ 처럼 데이터셋 번호를 붙여서 이름이 겹치지 않게 해요.
- 데이터셋마다 따로 채점할 수 있게 data_d0.yaml, data_d1.yaml도 만들어요 (검증/시험이 그 데이터셋 것만).
"""

import argparse
import os
import pathlib
import shutil

import yaml

SPLITS = ("train", "valid", "test")


def link_or_copy(src, dst):
    """같은 디스크면 하드링크(용량 안 늘어남), 아니면 복사."""
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def class_names(data_yaml):
    names = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))["names"]
    return [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)


def main():
    ap = argparse.ArgumentParser(description="YOLO 데이터셋을 '공' 한 종류로 합치기")
    ap.add_argument("datasets", nargs="+", help="Roboflow에서 받은 데이터셋 폴더들 (data.yaml이 있는 곳)")
    ap.add_argument("--out", default="datasets/merged")
    args = ap.parse_args()

    out = pathlib.Path(args.out).resolve()
    for split in SPLITS:
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "labels").mkdir(parents=True, exist_ok=True)

    lists = {}                                  # (데이터셋 번호, split) → 사진 경로 목록
    print(f"{'번호':<4} {'데이터셋':<28} {'남긴 종류':<22} {'학습':>6} {'검증':>6} {'시험':>6} {'공 박스':>8} {'공 없는 사진':>12}")
    for k, src in enumerate(args.datasets):
        src = pathlib.Path(src).resolve()
        names = class_names(src / "data.yaml")
        keep = {i for i, n in enumerate(names) if "ball" in str(n).lower()}
        counts, balls, empty = {}, 0, 0
        for split in SPLITS:
            img_dir = src / split / "images"
            files = sorted(p for p in img_dir.glob("*") if p.is_file()) if img_dir.exists() else []
            counts[split] = len(files)
            lists[(k, split)] = []
            for img in files:
                new_name = f"d{k}_{img.name}"
                dst = out / split / "images" / new_name
                link_or_copy(img, dst)
                lists[(k, split)].append(str(dst))
                lines = []
                label = src / split / "labels" / f"{img.stem}.txt"
                if label.exists():
                    for line in label.read_text().splitlines():
                        parts = line.split()
                        if parts and int(float(parts[0])) in keep:
                            lines.append("0 " + " ".join(parts[1:]))
                balls += len(lines)
                empty += not lines
                (out / split / "labels" / f"{pathlib.Path(new_name).stem}.txt").write_text(
                    "\n".join(lines) + ("\n" if lines else ""))
        kept = ", ".join(names[i] for i in sorted(keep)) or "(없음!)"
        print(f"d{k:<3} {src.name[:28]:<28} {kept[:22]:<22} {counts['train']:>6} {counts['valid']:>6} "
              f"{counts['test']:>6} {balls:>8} {empty:>12}")

    base = {"path": str(out), "names": ["ball"]}
    (out / "data.yaml").write_text(yaml.safe_dump(
        {**base, "train": "train/images", "val": "valid/images", "test": "test/images"}), encoding="utf-8")
    for k in range(len(args.datasets)):                 # 데이터셋별 채점용
        for split in ("valid", "test"):
            (out / f"{split}_d{k}.txt").write_text("\n".join(lists[(k, split)]) + "\n")
        (out / f"data_d{k}.yaml").write_text(yaml.safe_dump(
            {**base, "train": "train/images", "val": f"valid_d{k}.txt", "test": f"test_d{k}.txt"}), encoding="utf-8")
    total = {s: sum(len(lists[(k, s)]) for k in range(len(args.datasets))) for s in SPLITS}
    print(f"\n합친 데이터셋: {out}  (학습 {total['train']:,} / 검증 {total['valid']:,} / 시험 {total['test']:,})")


if __name__ == "__main__":
    main()
