# 🏀 농구공 탐지기 (Basketball Detector)

유튜브 농구 영상을 틀어 두면, **영상 위에 바로** 농구공 박스와 지나간 길을 그려 줘요.
사진 12만 장으로 미리 학습된 YOLO를 농구공 사진으로 **전이 학습**(파인튜닝)해서 만들었어요.

## 결과 한눈에 보기

중계 화면 시험 사진 484장 기준 (해상도 960)이에요.

| 뇌 | 학습 데이터 | 정밀도 | 재현율 | mAP50 |
|---|---|---|---|---|
| v1 `basketball.pt` | 공 사진 4,545장, 640 해상도 | 72.7% | 45.9% | 51.2% |
| **v2 `basketball_v2.pt`** | + 중계 화면 8,595장, 960 해상도 | **94.0%** | **84.6%** | **89.5%** |

v1은 실제 유튜브에서 **작은 공을 거의 못 찾고, 관중 머리를 공으로 착각**했어요. v2는 그 두 문제를 고치려고 다시 학습한 버전이에요.

## 실행 방법

```
pip install -r requirements.txt
python watch_youtube.py
```

1. 브라우저에서 유튜브 농구 영상을 틀어 두고 실행해요.
2. 화면이 어두워지면 **경기장 부분만** 마우스로 드래그해서 골라요.
3. 영상 위에 주황 박스(공)와 궤적이 그려져요.
   - 박스는 클릭을 통과시켜서, 유튜브를 그대로 조작할 수 있어요.
   - 이 프로그램의 창은 **화면 캡처에 안 찍히게** 해 둬서, 영상 위에 겹쳐도 YOLO가 자기 박스를 다시 보지 않아요.
4. 작은 조절 창에서 바꿀 수 있는 것:
   - **찾는 해상도**(640~1600): 높을수록 작은 공을 잘 찾지만 느려요. v2는 960이 기본이에요.
   - **확신도 기준**: 낮추면 더 많이 찾지만(재현율 ↑) 헛것도 늘어요(정밀도 ↓).
   - 영역 다시 고르기, 멈춤

```
python watch_youtube.py --model brains/basketball.pt   # v1 뇌로 비교
python watch_youtube.py --model coco                   # 전이 학습 전 YOLO ('스포츠 공')
python watch_youtube.py --preview                      # 영상 위 대신 따로 미리보기 창
```

인텔 Core Ultra 7 노트북 CPU에서 해상도 960일 때 한 장에 약 70ms 걸려요 (초당 10장 안팎).

## 어떻게 만들었나

### 1. 전이 학습 (v1)
- 시작 모델: **YOLO26n** (가중치 약 250만 개, COCO 80종류로 미리 학습)
- 데이터: [Roboflow "Basketball Detection"](https://universe.roboflow.com/hobbys-dmlrg/basketball-detection-1mtj3) 4,545장
  - 공개 버전은 흑백으로 바뀌어 있고 사진이 3배로 불려 있어서, 내 작업 공간으로 복사한 뒤 **컬러 원본**으로 새 버전을 만들었어요.
  - 라벨이 `ball`과 `basketball`로 섞여 있어서 하나로 합쳤어요 (`single_cls`).
- 708개 부품 중 696개는 미리 배운 값을 그대로 가져오고, "80종류 중 뭔지" 답하던 12개만 "공" 1종류용으로 새로 만들어 전부 다시 학습했어요.
- Colab T4 GPU, 640 해상도, 60바퀴, 54분 → 시험 mAP50 **91.9%**

### 2. 문제 발견
실제 유튜브 중계에서는 두 가지가 안 됐어요.
- **작은 공**: 화면을 640으로 줄이면 15px짜리 공이 5px이 돼서, YOLO의 가장 작은 칸(8px)보다 작아져요.
- **관중 머리**: 학습 데이터에 공 없는 사진이 0장이라, "머리는 공이 아니다"를 배운 적이 없었어요.

### 3. 재학습 (v2)
- [Roboflow "Basketball-1"](https://universe.roboflow.com/testroom-bnm8h/basketball-1-gl9mk) (중계 화면 8,595장, Ball/Player/Referee)을 합쳤어요 ([merge_datasets.py](merge_datasets.py)).
  - 공만 남기고 선수/심판 라벨은 지웠어요. 라벨 없는 선수, 심판, 관중 머리는 "**공이 아닌 것**"으로 학습돼요.
  - 공 없는 사진 324장이 처음으로 생겼어요.
- v1 뇌에서 이어서 **960 해상도**로 25바퀴, Colab T4로 2시간 23분 걸렸어요.

| 시험 세트 | 뇌 | 정밀도 | 재현율 | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| 처음 데이터 (173장) | v1 | 94.1% | 87.8% | 93.2% | 63.0% |
| | v2 | 95.5% | 91.8% | 93.9% | 65.7% |
| **중계 화면 (484장)** | v1 | 72.7% | 45.9% | 51.2% | 28.6% |
| | **v2** | **94.0%** | **84.6%** | **89.5%** | **63.7%** |
| 전체 (657장) | v1 | 81.2% | 56.4% | 62.8% | 38.0% |
| | v2 | 95.1% | 85.7% | 90.6% | 63.8% |

(해상도 960 기준. 1280으로 채점하면 v2는 거의 같고(mAP50 90.5%), v1은 오히려 낮아져요.)

- 중계 화면에서 **재현율이 46% → 85%**: 작은 공을 거의 두 배 더 찾아요.
- 중계 화면에서 **정밀도가 73% → 94%**: 헛것(관중 머리 등)이 크게 줄었어요.
- 처음 데이터 점수는 떨어지지 않고 오히려 조금 올랐어요.

주의: 중계 데이터셋의 학습/시험 사진이 같은 경기 영상에서 나왔을 수 있어서, 시험 점수가 실제보다 좋게 나왔을 수 있어요. 진짜 시험은 처음 보는 유튜브 영상이에요.

## 직접 학습하기 (Colab GPU)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/minchaeinae/basketball-detector/blob/main/colab_train.ipynb)

[colab_train.ipynb](colab_train.ipynb)를 Colab에서 열고 위에서부터 실행하세요.
- ①~③: GPU 확인, 설치, 데이터 받기. ③번에는 Roboflow 내려받기 코드를 **직접** 붙여 넣어야 해요(API 키가 들어 있어요. GitHub에 올리지 마세요).
- ④~⑥: v1 학습
- ⑦~⑨: v2 재학습 (중계 화면 데이터 합치기 + 960 해상도)

## 파일

| 파일 | 내용 |
|---|---|
| [watch_youtube.py](watch_youtube.py) | 유튜브 화면 위에 공 박스 그리기 |
| [train.py](train.py) | YOLO 전이 학습 (Colab, 내 컴퓨터) |
| [merge_datasets.py](merge_datasets.py) | 데이터셋 여러 개를 '공' 한 종류로 합치기 |
| [compare.py](compare.py) | 뇌 여러 개를 데이터셋별 시험 사진으로 비교 |
| [colab_train.ipynb](colab_train.ipynb) | Colab 노트북 |
| `brains/` | 학습한 뇌 (`basketball.pt` v1, `basketball_v2.pt` v2) |

## 데이터 출처

- "Basketball Detection" by Hobbys, [Roboflow Universe](https://universe.roboflow.com/hobbys-dmlrg/basketball-detection-1mtj3), CC BY 4.0
- "Basketball-1" by TestRoom, [Roboflow Universe](https://universe.roboflow.com/testroom-bnm8h/basketball-1-gl9mk), CC BY 4.0
- YOLO: [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0)
