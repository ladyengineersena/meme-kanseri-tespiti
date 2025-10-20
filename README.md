[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

# Meme Kanseri Tespiti (Histopatoloji)  Patch Tabanlý CNN

Bu depo Python (3.10+) ile geliþtirilmiþtir. Histopatoloji görüntülerinden yama (patch) çýkarýmý yapýp ResNet18 tabanlý CNN ile sýnýflandýrma saðlar.

## Dil ve Teknoloji
- Python 3.10+
- PyTorch, Torchvision

## Kurulum
`ash
python -m venv .venv
. .venv\Scripts\Activate.ps1
pip install -r requirements.txt
`

## Veri Düzeni
`
DATA_ROOT/
  train/{benign, malignant}
  val/{benign, malignant}
  test/{benign, malignant}
`

## Eðitim
`ash
python src/train.py --data-root DATA_ROOT --epochs 20 --batch-size 64 --patch-size 224 --out-dir outputs
`

## Deðerlendirme
`ash
python src/evaluate.py --data-root DATA_ROOT --checkpoint outputs/best.pt --batch-size 64
`

## Tek Görüntü Tahmini
`ash
python -c "from src.utils import predict_image; print(predict_image('path/to/image.png','outputs/best.pt'))"
`

## Lisans
MIT

