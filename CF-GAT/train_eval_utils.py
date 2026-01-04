
from tqdm import tqdm
import  sys
from utils import cal_euler_angle
import torch
from torch.cuda.amp import GradScaler, autocast

def train_epoch(args,model,criterion, start_epoch,optimizer, data_loader, device, epoch,scaler):

    model =model.train()  # 开始训练

    data_loader = tqdm(data_loader, file=sys.stdout,smoothing=0.9)

    for index, (point, label ,heat_map,_) in enumerate(data_loader,start=start_epoch):


        heat_map = heat_map.to(device)  # seg: (Batch * point_num * landmark)
        label =label.to(device)
        point = point.permute(0, 2, 1).to(device)  # point: (Batch * num_point * num_dim)
        with autocast():
            pred,trans_feat = model(point)  # PAConv B 69 3   pt  B 207
            loss = criterion(pred,label, args, trans_feat).cuda()

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        euler,Deviation_value=cal_euler_angle(args,pred, label,partition="train")


    if not torch.isfinite(loss):
        print('WARNING: non-finite loss, ending training ', loss)
        sys.exit(1)


    # 等待所有进程计算完毕
    if device != torch.device("cpu"):
        torch.cuda.synchronize(device)

    return Deviation_value


@torch.no_grad()
def test(model,criterion, data_loader, device,args,epoch):
    classifier = model.eval()

    data_loader = tqdm(data_loader, file=sys.stdout)

    with torch.no_grad():
        with torch.cuda.amp.autocast():

            for index, (point, label,heat_map,_) in enumerate(data_loader):

                point = point.to(device)  # point: (Batch * num_point * num_dim)

                label = label.to(device)  # landmark : (Batch * landmark * num_dim)

                heat_map = heat_map.to(device)  # seg: (Batch * point_num * landmark)
                point_normal = point.permute(0, 2, 1)  # point_normal : (batch * num_dim * num_point)


                pred,trans_feat = classifier(point_normal.contiguous())
                loss = criterion(pred, label, args,trans_feat)

        distence,Deviation_value=cal_euler_angle(args,pred, label)


    # 等待所有进程计算完毕
    if device != torch.device("cpu"):
        torch.cuda.synchronize(device)

    return Deviation_value
