#YOLOv1的损失函数
#
#
import torch
import torch.nn as nn
from utils.calculation import loU

#parameters 接收pred,ture. pred Batch*S*S*(C+B*5)   注意：这里x,y,w,h的x,y是相对于全局的比例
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
        iou_b1=loU(predictions[...,21:25],targets[...,21:25])
        iou_b2=loU(predictions[...,26:30],targets[...,21:25])
        ious=torch.cat([iou_b2.unsqueeze(0),iou_b1.unsqueeze(0)],dim=0)

        #bestbox是优胜者标签，用于掩码,ious_maxes是优胜lou，用于动态置信度标签
        ious_maxes,bestbox=torch.max(ious,dim=0)

        #exist_box 有无负责物体掩码，unsqueeze是为让提取出的置信度有维度
        exist_box=targets[...,20].unsqueeze(3)

        # 损失函数，具体有坐标回归，置信度，概率分布。负责物体的框和不负责物体的框需分情况讨论
        #坐标回归，负责物体且置信度较大的框才有坐标回归，因此用到exist_box与bestbox掩码
        box_predictions=exist_box*(
        (
                bestbox*predictions[...,21:25]+(1-bestbox)*predictions[...,26:30]
         )
        )
        box_targets = exist_box * targets[..., 21:25]
        #对w,h取根，扩大误差对小框作用
        box_predictions_=box_predictions.clone()
        box_targets_=box_targets.clone()
        box_predictions_[...,2:4]=torch.sign(box_predictions_[...,2:4])*torch.sqrt(torch.abs(box_predictions[...,2:4])+1e-6)
        box_targets_[...,2:4]=torch.sqrt(torch.abs(box_targets[...,2:4]))
        #计算均方误差
        box_loss=self.mse(torch.flatten(box_predictions_,end_dim=-2),torch.flatten(box_targets_,end_dim=-2))

        #置信度计算
        # object，有物体负责，同样使用exist_box与bestbox掩码
        pred_box=bestbox*predictions[...,25:26]+(1-bestbox)*predictions[...,20:21]
        object_loss=self.mse(torch.flatten(exist_box*pred_box),torch.flatten((exist_box*targets[...,20:21]*ious_maxes)))

        #置信度计算
        #no object 无物体负责，使用exist_box掩码
        no_object_loss=self.mse(torch.flatten((1-exist_box)*predictions[...,20:21],start_dim=1),
                                torch.flatten((1-exist_box)*targets[...,20:21],start_dim=1))
        no_object_loss += self.mse(torch.flatten((1 - exist_box) * predictions[..., 25:26], start_dim=1),
                                  torch.flatten((1 - exist_box) * targets[..., 20:21], start_dim=1))
        #这个比较特殊，该框所属格子有物体负责，但该框不负责物体
        no_box_predictions = exist_box * (
            (
                bestbox * predictions[..., 20:21] + (1-bestbox) * predictions[..., 25:26]
            )
        )
        no_object_loss+=self.mse(torch.flatten(no_box_predictions, end_dim=-2),torch.flatten(torch.zeros_like((exist_box)*targets[...,20:21]), end_dim=-2))

        #分类概率计算
        #class_loss 只用负责物体的格子计算
        class_loss=self.mse(torch.flatten(exist_box*predictions[...,:20],end_dim=-2)
                            ,torch.flatten(exist_box*targets[...,:20],end_dim=-2))

        #loss总和
        loss=(self.lambda_coord*box_loss+object_loss+self.lambda_noobj*no_object_loss+class_loss)

        return loss

def ceshi():
    pass









