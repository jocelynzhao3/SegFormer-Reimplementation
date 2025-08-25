# SegFormer-B0 (Lightweight Segmentation Model)

Personal reimplementation of the lightweight **SegFormer-B0** model, originally proposed in the paper:

> **SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers**
> Xie, E., Wang, W., Yu, Z., Anandkumar, A., Alvarez, J. M., & Luo, P.
> *Advances in Neural Information Processing Systems (NeurIPS), 2021.*
> [Paper Link](https://arxiv.org/abs/2105.15203)

<img src="media/example1.png" width="550" />
<img src="media/example2.png" width="550" />
<img src="media/example3.png" width="550" />

## Project Goals
- Recreate a **lightweight semantic segmentation model** (B0 variant) from the SegFormer paper in TensorFlow/Keras
- Train and evaluate the model on KITTI road/lane segmentation dataset

## Installation
Clone this repo and create a conda environment to keep package installs clean
```bash
conda create -n segformer python=3.9
conda activate segformer
pip install -r requirements.txt
```
Deactivate conda environment
```bash
conda deactivate
```
Download [KITTI road dataset](https://www.cvlibs.net/datasets/kitti/eval_road.php) (0.5GB) and place folder in root directory, named "data_road"

## Usage
To visualize trained results:
```bash
python3 src/visualize.py
```

To train the model:
```bash
python3 src/train.py
```

To evaluate trained model on test set:
```bash
python3 src/eval.py
```

## Results and takeaways
The lightweight SegFormer-B0 model (~3.7M parameters) was trained on the KITTI road segmentaiton dataset. On the held-out test set, the model achieved around **.7 mIoU** (mean Intersection over Union).

Since transformers are highly data-hungry, I expanded the KITTI road segmentation dataset through augmentation. With only 289 original images, applying probabilistic transformations (horizontal flipping, color adjustments, etc.) provide diversity for training

## License
[MIT](https://choosealicense.com/licenses/mit/)
