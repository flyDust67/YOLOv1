#YOLOv1模型
#
#输出 BATCH*S*S*(C+B*5)维张量 这里x,y,w,h中x,y是相对于格子的
#在投入到loss时需要做转换
import torch
import torch.nn as nn

#模型架构配置，方便动态调试
architecture_config=[
    (7,64,2,3),
    "M",
    (3,192,1,1),
    "M",
    (1,128,1,0),
    (3,256,1,1),
    (1,256,1,0),
    (3,512,1,1),
    "M",
    [(1,256,1,0),(3,512,1,1),4],
    (1,512,1,0),
    (3,1024,1,1),
    "M",
    [(1,512,1,0),(3,1024,1,1),2],
    (3,1024,1,1),
    (3,1024,2,1),
    (3,1024,1,1),
    (3,1024,1,1),
]

#CNNBlock,一般CNN块
class CNNBlock(nn.Module):
    def __init__(self,in_channel,out_channel,kernel_size,stride,padding):
        super(CNNBlock, self).__init__()
        self.conv=nn.Conv2d(in_channel,out_channel,kernel_size,stride=stride,padding=padding,bias=False)
        self.batchnorm=nn.BatchNorm2d(out_channel)
        self.leackrelu=nn.LeakyReLU()

    def forward(self,x):
        return self.leackrelu(self.batchnorm(self.conv(x)))


class YOLOv1(nn.Module):
    def __init__(self,in_channels=3,**kwargs):
        super(YOLOv1, self).__init__()
        self.architecture=architecture_config
        self.in_channels=in_channels
        self.darknet=self._make_layer(self.architecture)
        self.fcs=self._make_fcs(**kwargs)

    def forward(self,x):
        #归一化，防止负值的严重影响
        return torch.abs(self.fcs(torch.flatten(self.darknet(x),start_dim=1)))

    #解析配置并构建
    def _make_layer(self,architecture):
        in_channels=self.in_channels
        layers=[]
        for layer in architecture:
            if(type(layer)==tuple):
                layers.append(CNNBlock(in_channels,out_channel=layer[1],kernel_size=layer[0],stride=layer[2],padding=layer[3]))
                in_channels=layer[1]

            elif (type(layer) == str):
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))

            elif(type(layer)==list):
                conv1=layer[0]
                conv2=layer[1]
                num_repeats=layer[2]
                for i in range(num_repeats):
                    layers.append(CNNBlock(in_channels,out_channel=conv1[1],kernel_size=conv1[0],stride=conv1[2],padding=conv1[3]))
                    layers.append(CNNBlock(conv1[1],out_channel=conv2[1],kernel_size=conv2[0],stride=conv2[2],padding=conv2[3]))
                    in_channels=conv2[1]
        return nn.Sequential(*layers)

    def _make_fcs(self,split_size,num_boxes,num_classes):
        S,B,C=split_size,num_boxes,num_classes
        return nn.Sequential(
            nn.Linear(1024*S*S,4096),
            nn.Dropout(0.0),
            nn.LeakyReLU(0.1),
            nn.Linear(4096,S*S*(C+B*5)),
        )

def ceshi(split_size=7,num_boxes=2,num_classes=20,model=YOLOv1):
    model=YOLOv1(split_size=split_size,num_boxes=num_boxes,num_classes=num_classes)
    x=torch.randn(1,3,448,448)
    y=model(x)
    print(model)
    print(y.shape)

if __name__=="__main__":
    ceshi()