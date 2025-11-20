from ablation.res50_net_inject_betav1_234 import DualFastnet
# import torch
from mindspore import Parameter as Variable
import pdb, os, argparse
import imageio
import utils
from datetime import datetime
from dataset.data_test import get_loader
import time
import glob
import sys
import logging
import mindspore.nn as nn
from tensorboardX import SummaryWriter
from metric.metric import *
from tqdm import tqdm
from mindspore.train.serialization import load_checkpoint, load_param_into_net
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig, LossMonitor, TimeMonitor
import mindspore.common.initializer as weight_init
from mindspore.train.model import Model
from mindspore import Tensor
from models.loss import StructureLoss
from skimage import img_as_ubyte
import mindspore
from models.lr_generator import get_lr


# warmup


# 多卡
# import torch.distributed as dist
# torch.cuda.set_device(0)

# 设置gpu
# gpusetting = '0'
# os.environ['CUDA_VISIBLE_DEVICES'] = gpusetting
def dif_test():
    global writer1
    parser = argparse.ArgumentParser()
    epoch=150
    warmup_epochs=1
    lr=1e-2
    lr_end=1e-4
    batchsize=1
    trainsize=128
    numworkers=1
    testflage=False
    save_checkpoint=True
    save_checkpoint_epochs=0.5
    pre_trained="./pre_trained/DIF-2_257.ckpt"
    # 多卡
    # parser.add_argument('--local_rank', type=int, default=0)
    # print("47")
    mindspore.set_context(device_target='CPU')
    # opt = parser.parse_args()
    if (testflage):
        print(
            "----------------------------------------!!!!!!Attention it's the Test stage !!!!!!----------------------------------------")
    print('Learning Rate: {}'.format(lr))
    # build models

    save = './save/time+{}-1+1-res50-mindspore'.format(time.strftime("%m%d-%H%M%S"))
    # 先记录一次文件名
    # logging.info(opt.save)
    if (testflage == False):
        # create_exp_dir_extend_2 是增强版,可以存三个文件夹
        utils.create_exp_dir_extend_2(save, scripts_to_save=glob.glob('*.py'),
                                      scripts_to_savemodel=glob.glob('./nets/*.py'),
                                      scripts_to_savemodel2=glob.glob('./models/*.py'))
        writer1 = SummaryWriter('./' + save)
        log_format = '%(asctime)s %(message)s'
        logging.basicConfig(stream=sys.stdout, level=logging.INFO, format=log_format, datefmt='%m/%d %I:%M:%S %p')
        fh = logging.FileHandler(os.path.join(save, 'log.txt'))
        fh.setFormatter(logging.Formatter(log_format))
        logging.getLogger().addHandler(fh)
        logging.info(save)

    # define net
    net = DualFastnet()

    # init weight
    param_dict = load_checkpoint(pre_trained)
    load_param_into_net(net, param_dict)
    net.set_train(False)



    # 测试集合
    dataset = 'LFSD'
    testing_root = './data/testSets/' + dataset + '/images/'
    testgt_root = './data/testSets/' + dataset + '/gts/'
    testdp_root = './data/testSets/' + dataset + '/depths/'

    print("start read files")


    # 我记得这个是mini-batch的数量
    # total_step = len(train_loader)
    # 测试的dataloader
    # test_dataset = MyTestData(test_dataRoot, transform=True)
    # test_samples = len(test_dataset)
    # test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=opt.batchsize, shuffle=False, num_workers=opt.numworkers, pin_memory=True)
    test_loader, test_samples = get_loader(testing_root, testdp_root, testgt_root, batchsize=batchsize,
                                           numworkers=numworkers, trainsize=trainsize, iftrain=False)

    step_size = test_loader.get_dataset_size()
    print(step_size)
    save_path = save

    # 设置callback
    time_cb = TimeMonitor(data_size=step_size*10)
    loss_cb = LossMonitor()
    cb = [time_cb, loss_cb]

    # cb += [print_inf]
    # !!!!!!!!!!!!!!!!
    # model.cuda()
    #
    # 一个BCEloss
    # loss_BCE = torch.nn.BCEWithLogitsLoss()

    # print("75")
    # params = net.get_parameters()
    # # 优化器
    # optimizer = nn.Adam(params, lr)

    # 定义loss
    # loss = StructureLoss()
    # net_with_loss = MyWithLossCell(net, loss)
    # # train_net = nn.TrainOneStepCell(net_with_loss, optimizer)
    # train_net = net_with_loss
    # optimizer = nn.AdamW(params, opt.lr, betas=(0.9, 0.999), weight_decay=0.01)  # adamW

    # 进一步节约显存
    # optimizer = bnb.nn.Adam8bit(params, opt.lr)
    # optimizer = bnb.nn.AdamW8bit(params,lr=opt.lr, betas=(0.9, 0.999), weight_decay=0.01)
    # 调整学习率
    # lr_scheduler = mindspore.nn.piecewise_constant_lr(opt.decay_epoch, opt.decay_lr)

    # print(torch.cuda.current_device())

    # scaler = torch.cuda.amp.GradScaler()

    # device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    # torch.cuda.set_device('cuda:{}'.format(gpus[1]))
#     metrics = {
#         'Fbeta': nn.Fbeta(1),
#         'loss': nn.Loss(),
#         'MAE': nn.MAE()
#     }

#     # 定义model
#     model = mindspore.Model(network=net,
#                   loss_fn=None,
#                   optimizer=optimizer,
#                   metrics=metrics,
#                   eval_network=train_net,
#                   )
    print("Let's go!")
    # model.fit(2, train_dataset=train_loader, valid_dataset=test_loader, callbacks=cb)
    #
    # print("model.train")
    # res = model.eval(test_loader)
    # print("result:", res, "ckpt=", pre_trained)
    counter = 0
    
    for image_index, data in enumerate(test_loader.create_dict_iterator(num_epochs=1)):
        # image,depth, target,name = data
        # print(name[0])
        # print(depth.shape)
        print('current image index is {:04d}'.format(image_index))
        name = data["name"]
        name = str(name)
        # print(name)
        name = name[2:-2]
        print(name)
        
        output = mindspore.ops.stop_gradient(net(data["image"],data["depth"]))
        # print(output.shape)
        squeeze = mindspore.ops.Squeeze()
        output = mindspore.ops.stop_gradient(squeeze(output))
        # print(output.shape)
        sigmoid = nn.Sigmoid()
        output = sigmoid(output)
        predict_rgb = output.asnumpy()
        # print(predict_rgb.shape)
        max_pred_array = predict_rgb.max()
        min_pred_array = predict_rgb.min()
        if max_pred_array == min_pred_array:
            predict_rgb = predict_rgb / 255
        else:
            predict_rgb = (predict_rgb - min_pred_array) / (max_pred_array - min_pred_array)# 这个负责写图
        print(name)
        print(str(save_path)+"/" + str(name))
        imageio.imwrite(save_path +"/"+ name, img_as_ubyte(predict_rgb))
    print("program ends")



if __name__ == '__main__':
    dif_test()
