#YOLOv1的损失函数
#
#
import torch
import torch.nn as nn
from utils.calculation import IOU


class YOLOLoss(nn.Module):
    def __init__(self,S=7,B=2,C=20):
        super(YOLOLoss, self).__init__()
        self.S = S
        self.B = B
        self.C = C
        self.lambda_noobj=0.5
        self.lambda_coord=5
        self.mse=nn.MSELoss(reduction='sum')

    def forward(self, predictions, targets):
        predictions=predictions.reshape(-1,self.S,self.S,self.C+self.B*5)

        #分别得到两个框的交并比矩阵，没有拓展，只针对B=2
        iou_b1=IOU(predictions[...,21:25],targets[...,21:25])
        iou_b2=IOU(predictions[...,26:30],targets[...,21:25])
        ious=torch.cat([iou_b2.unsqueeze(0),iou_b1.unsqueeze(0)],dim=0)

        #bestbox是优胜者标签，用于掩码,ious_maxes是优胜lou用于动态置信度标签
        ious_maxes,bestbox=torch.max(ious,dim=0)

        #exist_box 有无物体掩码
        exist_box=targets[...,20].unsqueeze(3)

        # 损失函数，具体有坐标回归，置信度，概率分布。负责物体的框和不负责物体的框需分情况讨论
        #坐标回归
        box_predictions=exist_box*(
        (
                bestbox*predictions[...,21:25]+(1-bestbox)*predictions[...,26:30]
         )
        )

        box_targets = exist_box * targets[..., 21:25]
        #对w,h取根
        box_predictions[...,2:4]=torch.sqrt(torch.abs(box_predictions[...,2:4])+1e-6)
        box_targets[...,2:4]=torch.sqrt(torch.abs(box_targets[...,2:4]))

        #计算均方误差
        box_loss=self.mse(torch.flatten(box_predictions,end_dim=-2),torch.flatten(box_targets,end_dim=-2))


        #置信度计算
        # object
        pred_box=bestbox*predictions[...,25:26]+(1-bestbox)*predictions[...,20:21]

        object_loss=self.mse(torch.flatten(exist_box*pred_box),torch.flatten((exist_box*targets[...,20:21]*ious_maxes.unsqueeze(-1))))

        #置信度计算
        #no object
        no_object_loss=self.mse(torch.flatten((1-exist_box)*predictions[...,20:21],start_dim=1),
                                torch.flatten((1-exist_box)*targets[...,20:21],start_dim=1))
        no_object_loss += self.mse(torch.flatten((1 - exist_box) * predictions[..., 25:26], start_dim=1),
                                  torch.flatten((1 - exist_box) * targets[..., 20:21], start_dim=1))
        no_box_predictions = exist_box * (
            (
                (1-bestbox) * predictions[..., 20:21] + bestbox * predictions[..., 25:26]
            )
        )
        no_object_loss+=self.mse(torch.flatten(no_box_predictions, end_dim=-2),torch.flatten(torch.zeros_like((exist_box)*targets[...,20:21]), end_dim=-2))

        #分类概率计算
        #class_loss
        class_loss=self.mse(torch.flatten(exist_box*predictions[...,:20],end_dim=-2)
                            ,torch.flatten(exist_box*targets[...,:20],end_dim=-2))
        loss=(self.lambda_coord*box_loss+object_loss+self.lambda_noobj*no_object_loss+class_loss)

        return loss

def ceshi():
    pass