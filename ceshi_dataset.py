import torch
import cv2
import numpy as np
from torchvision import transforms
from dataset import VOCDataset


def ceshi():
    # 定义 transform
    test_transform = transforms.Compose([
        transforms.Resize((448, 448)),
        transforms.ToTensor(),
    ])

    dataset = VOCDataset(
        csv_file="data/train.csv",
        img_dir="data/images",
        label_dir="data/labels",
        transform=test_transform
    )

    # 随机取一张
    idx = np.random.randint(0, len(dataset))
    image, label_matrix = dataset[idx]

    # Tensor 转 OpenCV 格式 (3, 448, 448) -> (448, 448, 3)
    img_cv = image.permute(1, 2, 0).numpy()
    img_cv = (img_cv * 255).astype(np.uint8)
    img_cv = cv2.cvtColor(img_cv, cv2.COLOR_RGB2BGR)

    S = 7
    found_any = False
    for i in range(S):
        for j in range(S):
            if label_matrix[i, j, 20] == 1:  # 置信度
                found_any = True
                # 提取坐标
                x_cell, y_cell, w_perc, h_perc = label_matrix[i, j, 21:25]

                # 还原回全局 0~1 坐标
                x_global = (j + x_cell) / S
                y_global = (i + y_cell) / S

                # 还原到 448 像素坐标
                x_center, y_center = x_global * 448, y_global * 448
                w_px, h_px = w_perc * 448, h_perc * 448

                xmin = int(x_center - w_px / 2)
                ymin = int(y_center - h_px / 2)
                xmax = int(x_center + w_px / 2)
                ymax = int(x_center + h_px / 2)

                print(f"检测到物体! 格子:[{i},{j}], 像素范围:({xmin},{ymin}) to ({xmax},{ymax})")

                cv2.rectangle(img_cv, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
                # 画出格子的位置（可选，用于调试）
                cv2.circle(img_cv, (int(x_center), int(y_center)), 3, (0, 0, 255), -1)

    if not found_any:
        print("警告：该图片的 label_matrix 中没有检测到任何物体！检查 label 文件是否有内容。")

    cv2.imshow("Dataset Check", img_cv)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    while(True):
        ceshi()