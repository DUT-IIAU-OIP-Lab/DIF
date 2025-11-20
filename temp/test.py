import torch
import pdb, os, argparse
import imageio
# from nets.res50_net_inject_betav1 import DualFastnet
# from nets.swin_tiny_new_injectv3af234 import DualFastnet
# from nets.VGG16_net_injectv3_2 import DualFastnet
# from  nets.mobiev2_net_inject_betav1 import DualFastnet
# from ablation.res50_net_inject_betav1_01234  import DualFastnet
from ablation.res50_net_inject_betav1_234  import DualFastnet
# from application.HAINet.HAI_models import HAIMNet_VGG
# from nets.swin_small_new_injectv3af234 import DualFastnet
# from application.CPD.CPD_ResNet_models import CPD_ResNet
# from application.F3Net.net_inj import F3Net
# from nets.mobiev2_net_inject_betav1 import DualFastnet
from dataset.data_RGB import get_loader
from skimage import img_as_ubyte
from metric.metric import CalFM,CalMAE,CalSM
# from torchvision import transforms

parser = argparse.ArgumentParser()
parser.add_argument('--testsize', type=int, default=256, help='testing size')
parser.add_argument('--numworkers', type=int, default=8, help='the number of workers')
opt = parser.parse_args()

dataset_path = '/home/zakeyao/DATASET_ori/SOD/RGBD/TesetSet'
model = DualFastnet()

# load_name = '/home/zakeyao/SODNet/lightRGBD/save/time:0204-154335-1+1-res50-no-aba-F3loss-128-234layer/best_epoch.pth'
# load_name = '/home/zakeyao/SODNet/lightRGBD/save/time:0206-232905-1+1-res2net-no-F3loss-128-234layer/best_epoch.pth'
# load_name = '/home/zakeyao/SODNet/lightRGBD/save/time:0131-012633-1+1-res50-no-betav1-F3loss-128/best_epoch.pth'
# load_name = '/home/zakeyao/SODNet/lightRGBD/save/time:0226-010519-1+1-swin-no-tiny-adam-injectswindense-234-rfb-128/best_epoch.pth'
# load_name = '/home/zakeyao/SODNet/lightRGBD/save/time:0225-122614-1+1-swin-no-tiny-adam-injectswindense-234-rfb-128/best_epoch.pth'
load_name = '/home/zakeyao/SODNet/lightRGBD/save/time:0413-204923-1+1-res50-RedWeb-beta-F3loss-128-234layer/best_epoch.pth'
# load_name = '/home/zakeyao/SODNet/lightRGBD/save/time:0224-165244-1+1-res50-aba-3dataset-beta-F3loss-128-34layer-finalfffff3/best_epoch.pth'
# load_name = '/home/zakeyao/SODNet/lightRGBD/save/time:0220-234320-1+1-res50-aba-3dataset-beta-F3loss-128-234layer/checkpoint/102.pth'
split_name = load_name.split('/')[6]
print(split_name)
model.cuda()
a = torch.load(load_name)
# model = torch.nn.DataParallel(model)
model.load_state_dict(a)
model.eval()
# test_datasets=['/DUT-RGBD/test_data','/NJUD/test_data','/NLPR/test_data']
# test_datasets=['/DUT-RGBD/test_data','/STEREO1000']
test_datasets=['/DUT-RGBD/test_data','/ReDWeb-S/test_data']
# test_datasets = [ '/DUT-RGBD/test_data']
# test_datasets = [ '/LFSD']
# test_datasets = [ '/NJU2K']
# test_datasets = [ '/NJUD/test_data']
# test_datasets = [ '/NLPR/test_data']
# test_datasets = [ '/RGBD135']
# test_datasets = [ '/SSD']
# test_datasets = [ '/STEREO']
# test_datasets = [ '/STEREO1000']
# test_datasets = [ '/SIP']
# test_datasets = [ '/NLPR/test_data','/RGBD135']
# test_datasets=['/DUT-RGBD/test_data','/LFSD','/NJUD/test_data','/NLPR/test_data','/RGBD135','/SSD','/STEREO','/SIP']
# test_datasets=['/DUT-RGBD/test_data','/LFSD','/NJUD/test_data','/NLPR/test_data','/RGBD135','/SSD','/STEREO','/SIP','/STEREO1000']
# test_datasets=['/DUT-RGBD/test_data','/LFSD','/NLPR/test_data','/RGBD135','/SSD','/STEREO','/SIP','/NJU2K']
# test_datasets=['/DUT-RGBD/test_data','/LFSD','/NLPR/test_data','/RGBD135','/SSD','/STEREO','/SIP','/NJU2K','/STEREO1000']

# test_datasets=['/DUT-RGBD/test_data','/NJUD/test_data','/NLPR/test_data','/SIP']
#
#time_start=time.time()
# device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
conter = 0
F_dic ={}
Fmax_dic ={}
MAE_dic ={}
S_dic ={}
for dataset in test_datasets:
    #
    print(test_datasets[conter])

    save_path = './results-final/'+split_name+'/'+test_datasets[conter].split('/')[1]+'/'
    conter +=1
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    image_root = dataset_path + dataset + '/images/'
    gt_root = dataset_path + dataset + '/gts/'
    depth_root = dataset_path + dataset + '/depths/'
    test_loader, test_samples = get_loader(image_root, depth_root, gt_root, batchsize=1,
                                           numworkers=opt.numworkers, trainsize=opt.testsize)
    cal_fm = CalFM(num=test_samples)# cal是一个对象
    cal_mae = CalMAE(num=test_samples)
    cal_sm = CalSM(num=test_samples)
    for step, packs in enumerate(test_loader):
        input,depth, target,name = packs
        input = input.cuda(non_blocking=True)
        target = target.cuda(non_blocking=True)
        target =torch.squeeze(target)
        depth = depth.cuda(non_blocking=True)
        n, c, h, w = depth.size()
        depth = depth.view(n, h, w, 1).repeat(1, 1, 1, 3)
        depth = depth.transpose(3, 1)
        depth = depth.transpose(3, 2)
        #torch.no_grad() 是一个上下文管理器，被该语句 wrap 起来的部分将不会track 梯度。
        with torch.no_grad():
            # output_rgb = model(input.to(device),depth.to(device))
            # output_rgb,_ = model(input.cuda(),depth.cuda())
            # output_rgb,_ = model(input.cuda())
            out1u = model(input.cuda(),depth.cuda())
            output_rgb = torch.squeeze(out1u)
        predict_rgb = output_rgb.sigmoid().cpu().detach().numpy()
        max_pred_array = predict_rgb.max()
        min_pred_array = predict_rgb.min()
        if max_pred_array == min_pred_array:
            predict_rgb = predict_rgb / 255
        else:
            predict_rgb = (predict_rgb - min_pred_array) / (max_pred_array - min_pred_array)

        cal_fm.update(predict_rgb,target.data.cpu().detach().numpy())
        cal_mae.update(predict_rgb,target.data.cpu().detach().numpy())
        cal_sm.update(predict_rgb,target.data.cpu().detach().numpy())

        # 这个负责写图
        imageio.imwrite(save_path + name[0], img_as_ubyte(predict_rgb))

    _,maxf,mmf,_,_=cal_fm.show()
    mae = cal_mae.show()
    sm = cal_sm.show()
    F_dic[test_datasets[conter-1].split('/')[1]] = mmf
    Fmax_dic[test_datasets[conter-1].split('/')[1]] = maxf
    MAE_dic[test_datasets[conter-1].split('/')[1]] = mae
    S_dic[test_datasets[conter-1].split('/')[1]] =sm
print(split_name)
print("maxF-measure")
print(Fmax_dic)
print("F-measure")
print(F_dic)
print("MAE")
print(MAE_dic)
print("S-measure")
print(S_dic)