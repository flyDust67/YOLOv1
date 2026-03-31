import torch
import torchvision.transforms as transforms
import torch.optim as optim
from torch.utils.data import Subset
from tqdm import tqdm
from torch.utils.data import DataLoader
from YOLO.YOLOv1.YOLOv1 import YOLOv1
from YOLO.YOLOv1.loss import YOLOLoss
from dataset import VOCDataset
from utils.calculation import loU,NMS,mAP
from utils.train_tools import Save_Model,Load_Model,Continue_Train
from utils.boxoperation import GetmAPBoxes

#HyperParameters
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'

LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0
BATCH_SIZE = 16
SAVE_MODEL_PATH = './save/'
SAVE_LOG_PATH = './save/'

prob_threshold = 0.2
iou_threshold = 0.5

SAVE_MODEL=False
LOAD_MODEL=False
CONTINUE_TRAIN=False

EPOCHS = 500


def train(model,optimizer,scadule,train_loader,lossfn,epoch):
    model.train()
    meanloss=0
    loop=tqdm(train_loader)
    for idx,(x,y) in enumerate(loop):
        x,y=x.to(DEVICE),y.to(DEVICE)
        optimizer.zero_grad()
        output=model(x)
        loss=lossfn(output,y)
        meanloss+=loss.item()
        loss.backward()
        optimizer.step()
        loop.set_postfix(loss=loss.item())
        # scadule.step()
    print('第{}轮训练'.format(epoch),'mean loss:',meanloss/len(train_loader))


def main():
    YOLO = YOLOv1(split_size=7,num_boxes=2,num_classes=20).to(DEVICE)
    optimizer=optim.Adam(YOLO.parameters(),lr=LEARNING_RATE,weight_decay=WEIGHT_DECAY)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=EPOCHS)
    dataset=VOCDataset("./data/train.csv","data/images","data/labels",S=7,B=2,C=20,transform=transforms.Compose([transforms.Resize((448,448)),transforms.ToTensor()]))
    #为快速测试模型，采用小样本过拟合的方法
    small_indices=list(range(8))
    small_dataset=Subset(dataset,small_indices)
    train_loader = DataLoader(small_dataset,batch_size=BATCH_SIZE,shuffle=True)
    lossfn=YOLOLoss()
    for epoch in tqdm(range(EPOCHS)):
        print(f"第{epoch}开始训练")
        train(YOLO,optimizer,scadule=schedule,train_loader=train_loader,lossfn=lossfn,epoch=epoch)

        x_list,y_list=GetmAPBoxes(YOLO,train_loader,prob_threshold,iou_threshold)
        mAP_val=mAP(x_list,y_list,20,iou_threshold=iou_threshold)
        print("模型筛选出的框",x_list,"      ","实际的框",y_list)
        print(f"第{epoch}轮mAP_val:{mAP_val}")
    Save_Model(YOLO,optimizer,schedule,EPOCHS,SAVE_MODEL_PATH)

if __name__=='__main__':
    seed=123
    torch.manual_seed(seed)
    main()