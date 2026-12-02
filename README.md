# 🏀 농구공 탐지기 (Basketball Detector)

유튜브 농구 영상에서 **농구공을 찾아 박스를 그리는** YOLO 모델을 만들어요.
사진 12만 장으로 미리 학습된 YOLO를 농구공 사진 4,545장으로 **전이 학습(파인튜닝)**해요.

> 🚧 만드는 중이에요. 학습 결과와 유튜브 화면에서 공 찾기는 곧 추가돼요.

## 학습하기 (Colab GPU)

[colab_train.ipynb](colab_train.ipynb)를 Colab에서 열어 위에서부터 실행하세요.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/minchaeinae/basketball-detector/blob/main/colab_train.ipynb)

내 컴퓨터에서 학습하려면 (GPU가 없으면 몇 시간 걸려요):

```
pip install -r requirements.txt
python train.py --data 데이터폴더/data.yaml
```

## 데이터

[Roboflow Universe "Basketball Detection"](https://universe.roboflow.com/hobbys-dmlrg/basketball-detection-1mtj3) (by Hobbys, CC BY 4.0)을 사용해요.
원본 공개 버전은 흑백으로 바뀌어 있고 사진이 3배로 불려 있어서, 내 작업 공간으로 복사한 뒤 **컬러 원본 그대로** 새 버전을 만들었어요.

| | 사진 수 |
|---|---|
| 학습 | 4,024장 |
| 검증 | 348장 |
| 시험 | 173장 |

라벨 이름이 `ball`(4,706개)과 `basketball`(8개)로 섞여 있어서, 학습할 때 하나로 합쳐요 (`single_cls`).
