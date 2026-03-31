import torch
import torchvision.transforms as transforms
from YOLO.YOLOv1.YOLOv1 import YOLOv1
from dataset import VOCDataset
from utils.calculation import NMS
from utils.boxoperation import SlotToAll, TensorToNMSList
from utils.tools import draw_boxes  # 导入刚才定义的函数
import random
# 配置
DEVICE = "cpu"
WEIGHTS = "./save/checkpoint/500.pth"
DATA_CSV = "./data/train.csv"
S, B, C = 7, 2, 20


def run_test(img_idx=0, prob_threshold=0.01):
    # 1. 加载模型
    model = YOLOv1(split_size=S, num_boxes=B, num_classes=C).to(DEVICE)
    checkpoint = torch.load(WEIGHTS, map_location=DEVICE)
    model.load_state_dict(checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint)
    model.eval()

    # 2. 获取数据
    transform = transforms.Compose([transforms.Resize((448, 448)), transforms.ToTensor()])
    dataset = VOCDataset(DATA_CSV, "data/images", "data/labels", S=S, B=B, C=C, transform=transform)
    image, label = dataset[img_idx]
    # 3. 推理
    with torch.no_grad():
        out = model(image.unsqueeze(0).to(DEVICE))
        out = out.reshape(-1, S, S, C + B * 5)

        # 关键步骤：格子转全局
        #
        out_all = SlotToAll(out, split_size=S, device=DEVICE)

        # 转为NMS列表并过滤
        boxes = TensorToNMSList(out_all[0])
        refined_boxes = NMS(boxes, prob_threshold=prob_threshold, iou_threshold=0.4)

    # 4. 可视化预测结果
    print(f"图片 {img_idx} 检测到 {len(refined_boxes)} 个框")
    draw_boxes(image, refined_boxes, title=f"Predict (prob_thresh={prob_threshold})")
    label=SlotToAll(label,split_size=S,device=DEVICE)
    # 5. (可选) 可视化真实标签对比
    true_boxes = TensorToNMSList(label,"y")
    # 真实标签 conf 为 1，不需要 NMS 过滤，直接画
    draw_boxes(image, true_boxes, title="Ground Truth")
    print(true_boxes)

if __name__ == "__main__":
    # 建议先用极低阈值查看模型是否输出了有效的框
    run_test(img_idx=1, prob_threshold=0.3)