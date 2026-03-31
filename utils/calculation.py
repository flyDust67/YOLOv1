import torch
from collections import Counter
#求交并比
#parameters: pred_boxes [...,] 这里x,y是相对于全局的比例(在计算不同格子的时候，如果是同一个格子就没有问题（eg:loss中）)
def loU(pred_boxes, target_boxes, point_format="midpoint"):
    if point_format == "midpoint":
        # 计算预测框的四个角
        pred_x1 = pred_boxes[..., 0:1] - pred_boxes[..., 2:3] / 2
        pred_y1 = pred_boxes[..., 1:2] - pred_boxes[..., 3:4] / 2
        pred_x2 = pred_boxes[..., 0:1] + pred_boxes[..., 2:3] / 2
        pred_y2 = pred_boxes[..., 1:2] + pred_boxes[..., 3:4] / 2

        # 计算目标框的四个角
        target_x1 = target_boxes[..., 0:1] - target_boxes[..., 2:3] / 2
        target_y1 = target_boxes[..., 1:2] - target_boxes[..., 3:4] / 2
        target_x2 = target_boxes[..., 0:1] + target_boxes[..., 2:3] / 2
        target_y2 = target_boxes[..., 1:2] + target_boxes[..., 3:4] / 2

    elif point_format == "corner":
        pred_x1, pred_y1 = pred_boxes[..., 0:1], pred_boxes[..., 1:2]
        pred_x2, pred_y2 = pred_boxes[..., 2:3], pred_boxes[..., 3:4]
        target_x1, target_y1 = target_boxes[..., 0:1], target_boxes[..., 1:2]
        target_x2, target_y2 = target_boxes[..., 2:3], target_boxes[..., 3:4]

    # 交集区域的坐标计算
    x1 = torch.max(pred_x1, target_x1)
    y1 = torch.max(pred_y1, target_y1)
    x2 = torch.min(pred_x2, target_x2)
    y2 = torch.min(pred_y2, target_y2)

    #计算交集面积，使用 .clamp(0) 确保没有交集时面积为 0
    intersection = (x2 - x1).clamp(0) * (y2 - y1).clamp(0)

    # 计算各自面积
    area_pred = torch.abs((pred_x2 - pred_x1) * (pred_y2 - pred_y1))
    area_target = torch.abs((target_x2 - target_x1) * (target_y2 - target_y1))

    # 返回 IoU
    return intersection / (area_pred + area_target - intersection + 1e-6)


#非极大值抑制
#predictions使用列表，逻辑更加清晰，虽然速度比较慢
#predictions: [box] box:[class,p,x,y,w,h]   x,y是相对于全局的比例
def NMS(predictions,prob_threshold,iou_threshold,point_format="midpoint"):

    bboxes=[box for box in predictions if box[1]>prob_threshold ]
    bboxes=sorted(bboxes,key=lambda box: box[1],reverse=True)
    bboxes_nms=[]
    while bboxes:
        chosen_box=bboxes.pop(0)
        bboxes=[box
                for box in bboxes
                if box[0]!=chosen_box[0]
                or loU(torch.tensor(chosen_box[2:]),torch.tensor(box[2:]),point_format=point_format)<iou_threshold
            ]
        bboxes_nms.append(chosen_box)

    return bboxes_nms


def mAP(pred_boxes,true_boxes,classes,iou_threshold,point_format="midpoint"):
    #pred_boxes : [idx,class,p,x1,y1,x2,y2]
    #true_boxes : [idx,class,p,x1,y1,x2,y2]
    #为了求准确率与召回率，显然需要匹配pred和true，怎样匹配？
    #显然idx要相同，class可能不同，由于YOLO特性
    #不妨认为idx相同，iou最大者即为相应的框
    #由于有许多类别，每个类别都需要计算
    #pred_boxes是经由非极大值抑制筛选出的

    every_class_AP=[]

    for c in range(classes):
        pred_c_boxes=[box for box in pred_boxes if box[1]==c]
        true_c_boxes=[box for box in true_boxes if box[1]==c]
        pred_c_boxes.sort(key=lambda box: box[2], reverse=True)
        TP=[]
        FP=[]
        precision=[]
        recall=[]
        # 为了计算召回率
        # 提前计算true_c数量
        num_true_c = len([box_ for box_ in true_boxes if box_[1] == c])
        #没有这个类别就跳过
        if num_true_c == 0:
            continue
        #为了实现剔除已经访问过的true_box
        # 选取过的true不再选一次
        # 建立点名表
        true_counter = Counter(gt[0] for gt in true_c_boxes)
        for key, val in true_counter.items():
            true_counter[key] = torch.zeros(val)

        for box in pred_c_boxes:
            true_pred_boxes=[box_ for box_ in true_c_boxes if box_[0]==box[0]]
            if len(true_pred_boxes)==0:
                TP.append(0)
                FP.append(1)
                continue
            true_pred_iou=[loU(torch.tensor(box[3:]),torch.tensor(box_[3:]),point_format=point_format) for box_ in true_pred_boxes]
            if len(true_pred_iou)==0:
                idx=-1
                max_iou=0
            else:
                max_iou,idx=torch.max(torch.tensor(true_pred_iou),dim=0)
            if true_counter[box[0]][idx]==1:
                #此时已经访问过
                TP.append(0)
                FP.append(1)
            else:
                true_counter[box[0]][idx]=1
                if max_iou>iou_threshold:
                    TP.append(1)
                    FP.append(0)
                else:
                    FP.append(1)
                    TP.append(0)

        #计算AP
        if len(TP)==0:
            every_class_AP.append(0)
            continue
        cum_FP=torch.cumsum(torch.tensor(FP),dim=0)
        cum_TP=torch.cumsum(torch.tensor(TP),dim=0)
        precision=cum_TP/(cum_FP+cum_TP+1e-6)
        recalls=cum_TP/num_true_c

        precision=torch.cat([torch.tensor([1.0]),precision])
        recalls=torch.cat([torch.tensor([0.0]),recalls])

        #平滑PR曲线
        for i in range(len(precision)-2,-1,-1):
            precision[i]=torch.max(precision[i],precision[i+1])

        #计算AP面积
        length=recalls[1:]-recalls[:-1]
        height=precision[1:]
        area=(length*height).sum().item()
        every_class_AP.append(area)

    every_class_AP=torch.tensor(every_class_AP).float()
    return every_class_AP.mean().item()




