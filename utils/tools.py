import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch

VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]


def draw_boxes(image, nms_boxes, image_size=448, title="Prediction"):
    """
    基础画图函数
    image: (3, 448, 448) 的 Tensor 或 ndarray
    nms_boxes: [[class_id, conf, x, y, w, h], ...] 比例坐标
    """
    if isinstance(image, torch.Tensor):
        img = image.permute(1, 2, 0).to("cpu").detach().numpy()
        img = np.clip(img * 255, 0, 255).astype(np.uint8)
    else:
        img = image

    fig, ax = plt.subplots(1)
    ax.imshow(img)
    ax.set_title(title)

    for box in nms_boxes:
        cls_id, conf, x_c, y_c, w, h = box

        # 核心转换：中点比例坐标 -> 左上角像素坐标
        # 
        width = w * image_size
        height = h * image_size
        x1 = (x_c - w / 2) * image_size
        y1 = (y_c - h / 2) * image_size

        rect = patches.Rectangle(
            (x1, y1), width, height, linewidth=2, edgecolor="lime", facecolor="none"
        )
        ax.add_patch(rect)

        label = f"{VOC_CLASSES[int(cls_id)]} {conf:.2f}"
        ax.text(x1, y1, label, color="white", fontsize=8,
                bbox=dict(facecolor="lime", alpha=0.5, pad=0))

    plt.axis("off")
    plt.show()