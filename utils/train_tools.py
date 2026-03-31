import  torch
import os
#实现断点传续
def Save_Model(model,optimizer,scheduler,epoch,save_path):
    checkpoint={}
    if model:
        checkpoint['state_dict']=model.state_dict()
    if optimizer:
        checkpoint['optimizer']=optimizer.state_dict()
    if scheduler:
        checkpoint['scheduler']=scheduler.state_dict()
    if epoch:
        checkpoint['epoch']=epoch
    checkpoint_path=os.path.join(save_path,'checkpoint/'+str(epoch)+'.pth')
    torch.save(checkpoint,checkpoint_path)
    print(f"{epoch} checkpoint saved to {checkpoint_path}")


#实现模型加载
def Load_Model(model,checkpoint,device):
    if checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
        print(f"{checkpoint['epoch']}轮模型已加载成功")


#恢复训练
def Continue_Train(model,optimizer,scheduler,epoch,checkpoint):
    if checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        model.load_state_dict(checkpoint['state_dict'])
        epoch = checkpoint['epoch']
    print(f"训练将从{epoch}继续进行")



