import torch
import os
import pandas as pd
from PIL import Image

class VOCDataset(torch.utils.data.Dataset):
    def __init__(self,csv_file,img_dir,label_dir,S=7,B=2,C=20,transform=None):
        self.annotations=pd.read_csv(csv_file)       #读取csv文件
        self.img_dir=img_dir                         #图片路径
        self.label_dir=label_dir                     #标签路径
        self.transform=transform                     #图像变换
        self.S=S                                     #格子数
        self.B=B                                     #每个格子的框数
        self.C=C                                     #类别数

    # 对于自定义dataset来说，重载__getitem__与__len__()即可
    #重载长度
    def __len__(self):
        return len(self.annotations)
    #重载读取

    def __getitem__(self, idx):
        label_path=os.path.join(self.label_dir,self.annotations.iloc[idx,1])       #解析路径
        boxes=[]
        #获取标签
        with open(label_path) as f:
            for label in f.readlines():
                class_label,x,y,width,height=[float(x) if float(x)!=int(float(x)) else int(x)
                for x in label.replace('\n','').split()]
                boxes.append([class_label,x,y,width,height])
        #获取图片
        img_path=os.path.join(self.img_dir,self.annotations.iloc[idx,0])
        image=Image.open(img_path)
        #将标签转换为张量
        boxes=torch.tensor(boxes)

        #将图片转换为张量
        if self.transform:
            image=self.transform(image)

        #将标签转换为损失函数读取的S*S*(C+B*5)
        label_matrix=torch.zeros((self.S,self.S,self.C+5*self.B))
        for box in boxes:
            class_label,x,y,width,height=box.tolist()
            class_label=int(class_label)    #标签转为整数
            i,j=int(self.S*y),int(self.S*x) #获取i,j（x,y有多少格子长），从而算出在对应格子的比例
            x_cell,y_cell=self.S*x-j,self.S*y-i #算出在对应格子的比例
            width_cell,height_cell=(width,height)   #宽度与高度不用转换

            if label_matrix[i,j,20]==0:         #将对应格子置信度标签变为1
                label_matrix[i,j,20]=1
                box_coordinates=torch.tensor([x_cell,y_cell,width_cell,height_cell])
                label_matrix[i,j,21:25]=box_coordinates
                label_matrix[i,j,class_label]=1 #是该类别概率调为1

        return image,label_matrix               #返回图片与标签（输入与标签）

def ceshi():
    pass

if __name__ == '__main__':
    pass