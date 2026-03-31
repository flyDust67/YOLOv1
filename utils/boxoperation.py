import torch
from .calculation import  NMS
#完成对box的一些基本操作
#提供转化为可以进行mAP,NMS的数据，

import copy
import torch

def SlotToAll(pred_boxes,split_size,device):
    """将相对于格子的box转变为相对于全局的box，从而可以进行NMS，可以计算mAP"""
    # new_boxes=pred_boxes.clone()
    # for i in range(split_size):
    #     for j in range(split_size):
    #         new_boxes[...,i,j,21:22]=(new_boxes[...,i,j,21:22]+j)/split_size
    #         new_boxes[...,i,j,22:23]=(new_boxes[...,i,j,22:23]+i)/split_size
    #         new_boxes[...,i,j,26:27]=(new_boxes[...,i,j,26:27]+j)/split_size
    #         new_boxes[...,i,j,27:28]=(new_boxes[...,i,j,27:28]+i)/split_size
    # return new_boxes
    #上面是循环实现,不推荐使用
    #下面是矩阵操作实现
    new_boxes=pred_boxes.clone()
    range_x=torch.arange(0,split_size).repeat(split_size,1).to(device)
    range_y=torch.arange(0,split_size).repeat(split_size,1).t().to(device)
    range_x=range_x.unsqueeze(0).unsqueeze(-1)
    range_y=range_y.unsqueeze(0).unsqueeze(-1)
    new_boxes[...,21:22]=(pred_boxes[...,21:22]+range_x)/split_size
    new_boxes[...,26:27]=(pred_boxes[...,26:27]+range_x)/split_size
    new_boxes[...,22:23]=(pred_boxes[...,22:23]+range_y)/split_size
    new_boxes[...,27:28]=(pred_boxes[...,27:28]+range_y)/split_size
    return new_boxes

def AllToSlot(pred_boxes,split_size,device):
    """逆操作"""
    new_boxes = pred_boxes.clone()
    range_x = torch.arange(0, split_size).repeat(split_size, 1).to(device)
    range_y = torch.arange(0, split_size).repeat(split_size, 1).t().to(device)
    range_x = range_x.unsqueeze(0).unsqueeze(-1)
    range_y = range_y.unsqueeze(0).unsqueeze(-1)
    new_boxes[..., 21:22] = (pred_boxes[..., 21:22]*split_size - range_x)
    new_boxes[..., 26:27] = (pred_boxes[..., 26:27]*split_size - range_x)
    new_boxes[..., 22:23] = (pred_boxes[..., 22:23]*split_size - range_y)
    new_boxes[..., 27:28] = (pred_boxes[..., 27:28]*split_size - range_y)
    return new_boxes

def TensorToNMSList(pred_box,mode="x"):
    if mode=="y":
        best_class,idx=pred_box[...,0:20].max(-1)
        best_class=best_class.unsqueeze(-1)
        idx=idx.unsqueeze(-1)
        new_boxes=pred_box[...,20:21]*best_class
        new_boxes=torch.cat([idx,new_boxes,pred_box[...,21:25]],dim=-1)
        new_boxes=new_boxes.reshape((-1,6))
        new_boxes=new_boxes.tolist()
        new_boxes=[box for box in new_boxes if box[1]==1]   #过滤掉没用的框
        return new_boxes
    if mode=="x":
        best_class, idx = pred_box[..., 0:20].max(-1)
        best_class = best_class.unsqueeze(-1)
        idx = idx.unsqueeze(-1)
        new_boxes_one = pred_box[..., 20:21] * best_class
        new_boxes_two = pred_box[..., 25:26] * best_class
        new_boxes_one = torch.cat([idx, new_boxes_one, pred_box[..., 21:25]], dim=-1)
        new_boxes_two = torch.cat([idx, new_boxes_two, pred_box[..., 26:30]], dim=-1)
        new_boxes=torch.cat([new_boxes_one.unsqueeze(0), new_boxes_two.unsqueeze(0)], dim=0)
        new_boxes=new_boxes.reshape((-1,6))
        return new_boxes.tolist()

def GetmAPBoxes(model,train_loader,prob_threshold,iou_threshold,device='cuda',S=7,B=2,C=20):
    """"""
    mAPBoxes=[]
    mAPTrueBoxes=[]
    for batch_idx,(x,y) in enumerate(train_loader):
        """"""
        model.eval()
        x,y=x.to(device),y.to(device)
        with torch.no_grad():
            output=model(x)
            output=output.reshape((-1,S,S,C+B*5))
            output=SlotToAll(output,split_size=7,device='cuda')
            y=SlotToAll(y,split_size=7,device='cuda')
            for i in range(len(x)):
                id=i+batch_idx*train_loader.batch_size
                NMSList=TensorToNMSList(output[i])
                NMSList=NMS(NMSList,prob_threshold=prob_threshold,iou_threshold=iou_threshold)
                for NMS_ in NMSList:
                    NMS_.insert(0,id)
                mAPBoxes.extend(NMSList)
            for i in range(len(x)):
                id = i + batch_idx * train_loader.batch_size
                LabelNMSList=TensorToNMSList(y[i],"y")
                for NMS_ in LabelNMSList:
                    NMS_.insert(0,id)
                mAPTrueBoxes.extend(LabelNMSList)
    return (mAPBoxes,mAPTrueBoxes)


def GetNMSBoxes(model,image,mode="one",batchsize=1,S=7,B=2,C=20,prob_threshold=0.2,iou_threshold=0.5):
    """"""
    if mode=="one":
        output=model(image)
        output = output.reshape((-1, S, S, C + B * 5))
        output = SlotToAll(output, split_size=7, device='cuda')
        NMSList = TensorToNMSList(output)
        NMSList = NMS(NMSList, prob_threshold=prob_threshold, iou_threshold=iou_threshold)
        return NMSList



def NormToCommon(NMSBoxes,ImageSize=448,point_format="midpoint"):
    """接受NMS列表，将x1,y1,x2,y2(x,y,w,h)转换为像素值(如果输入为中点，转化为角点)，方便画图"""
    NMSBoxes_=copy.deepcopy(NMSBoxes)
    if point_format=="midpoint":
        for NMS_box in NMSBoxes_:
            x=NMS_box[2]
            y=NMS_box[3]
            w=NMS_box[4]
            h=NMS_box[5]
            NMS_box[2]=x*ImageSize-w*ImageSize/2
            NMS_box[3]=y*ImageSize-h*ImageSize/2
            NMS_box[4]=x*ImageSize+w*ImageSize/2
            NMS_box[5]=y*ImageSize+h*ImageSize/2
        return NMSBoxes_
    if point_format=="corner":
        for NMS_box in NMSBoxes_:
            x1=NMS_box[2]
            y1=NMS_box[3]
            x2=NMS_box[4]
            y2=NMS_box[5]
            NMS_box[2]=x1*ImageSize
            NMS_box[3]=y1*ImageSize
            NMS_box[4]=x2*ImageSize
            NMS_box[5]=y2*ImageSize
        return NMSBoxes_