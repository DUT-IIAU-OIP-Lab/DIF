from ablation.res50_net_inject_betav1_234 import DualFastnet
# import torch
from mindspore import Parameter as Variable
import os, argparse
import utils
from datetime import datetime
from dataset.data_RGB import get_loader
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
import mindspore
from models.lr_generator import get_lr


# warmup


# 多卡
# import torch.distributed as dist
# torch.cuda.set_device(0)

# 设置gpu
# gpusetting = '0'
# os.environ['CUDA_VISIBLE_DEVICES'] = gpusetting
def dif_train():
    global writer1
    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch', type=int, default=150, help='epoch number')
    parser.add_argument('--warmup_epochs', type=int, default=1, help='epoch number')
    parser.add_argument('--lr', type=float, default=1e-3, help='learning rate')
    parser.add_argument('--lr_end', type=float, default=1e-4, help='learning rate')
    parser.add_argument('--batchsize', type=int, default=48, help='training batch size')  # 48 感觉56好点
    parser.add_argument('--trainsize', type=int, default=128, help='training dataset size')  # 256
    parser.add_argument('--clip', type=float, default=0.5, help='gradient clipping margin')
    parser.add_argument('--numworkers', type=int, default=1, help='the number of workers')  # 设置为2不容易报错
    parser.add_argument('--testflage', type=bool, default=False, help='if the test stage, do no saving')
    parser.add_argument('--save_checkpoint', type=bool, default=True, help='true: save the ck for each checkpoint')
    parser.add_argument('--save_checkpoint_epochs', type=int, default=0.5, help='save ck per epochs')
    parser.add_argument('--pre_trained', type=str, default=None, help='Pretrained checkpoint path')
    # 多卡
    # parser.add_argument('--local_rank', type=int, default=0)
    # print("47")
    mindspore.set_context(device_target='Ascend', device_id=0)
    opt = parser.parse_args()
    if (opt.testflage):
        print(
            "----------------------------------------!!!!!!Attention it's the Test stage !!!!!!----------------------------------------")
    print('Learning Rate: {}'.format(opt.lr))
    # build models

    opt.save = './save/time+{}-1+1-res50-aba-3dataset-beta-F3loss-128-234layer'.format(time.strftime("%m%d-%H%M%S"))
    # 先记录一次文件名
    # logging.info(opt.save)
    if (opt.testflage == False):
        # create_exp_dir_extend_2 是增强版,可以存三个文件夹
        utils.create_exp_dir_extend_2(opt.save, scripts_to_save=glob.glob('*.py'),
                                      scripts_to_savemodel=glob.glob('./nets/*.py'),
                                      scripts_to_savemodel2=glob.glob('./models/*.py'))
        writer1 = SummaryWriter('./' + opt.save)
        log_format = '%(asctime)s %(message)s'
        logging.basicConfig(stream=sys.stdout, level=logging.INFO, format=log_format, datefmt='%m/%d %I:%M:%S %p')
        fh = logging.FileHandler(os.path.join(opt.save, 'log.txt'))
        fh.setFormatter(logging.Formatter(log_format))
        logging.getLogger().addHandler(fh)
        logging.info(opt.save)

    # define net
    net = DualFastnet()

    # init weight
    if opt.pre_trained:
        param_dict = load_checkpoint(opt.pre_trained)
        load_param_into_net(net, param_dict)
    else:
        for _, cell in net.cells_and_names():
            if isinstance(cell, nn.Conv2d):
                cell.weight.set_data(weight_init.initializer(weight_init.XavierUniform(),
                                                             cell.weight.shape,
                                                             cell.weight.dtype))
            if isinstance(cell, nn.Dense):
                cell.weight.set_data(weight_init.initializer(weight_init.TruncatedNormal(),
                                                             cell.weight.shape,
                                                             cell.weight.dtype))

    # init lr
    lr = get_lr(lr_init=opt.lr, lr_end=opt.lr_end, lr_max=opt.lr,
                warmup_epochs=opt.warmup_epochs, total_epochs=opt.epoch, steps_per_epoch=int(opt.epoch / 4),
                lr_decay_mode="step")
    lr = Tensor(lr)

    # 测试集合
    dataset = 'LFSD'
    testing_root = './data/testSets/' + dataset + '/images/'
    testgt_root = './data/testSets/' + dataset + '/gts/'
    testdp_root = './data/testSets/' + dataset + '/depths/'
    # 训练集合
    depth_root = './data/train_depth/'
    image_root = './data/train_images/'
    gt_root = './data/train_masks/'
    print("start read files")
    # 训练的dataloader
    # 输入的是训练的路径，然后是batch size， worker的数量，和图片的大小
    # train_dataset = MyData(train_dataRoot, transform=True)
    train_loader, train_samples = get_loader(image_root, depth_root, gt_root, batchsize=opt.batchsize,
                                             numworkers=opt.numworkers, trainsize=opt.trainsize, iftrain=True)

    print(train_samples)
    # 我记得这个是mini-batch的数量
    # total_step = len(train_loader)
    # 测试的dataloader
    # test_dataset = MyTestData(test_dataRoot, transform=True)
    # test_samples = len(test_dataset)
    # test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=opt.batchsize, shuffle=False, num_workers=opt.numworkers, pin_memory=True)
    test_loader, test_samples = get_loader(testing_root, testdp_root, testgt_root, batchsize=opt.batchsize,
                                           numworkers=opt.numworkers, trainsize=opt.trainsize, iftrain=False)

    step_size = train_loader.get_dataset_size()
    print(step_size)

    # 设置callback
    time_cb = TimeMonitor(data_size=step_size)
    loss_cb = LossMonitor()
    cb = [time_cb, loss_cb]
    if opt.save_checkpoint:
        config_ck = CheckpointConfig(int(opt.save_checkpoint_epochs * step_size),
                                     keep_checkpoint_max=10)
        ckpt_cb = ModelCheckpoint(prefix="DIF", directory=opt.save, config=config_ck)
        cb += [ckpt_cb]
    # cb += [print_inf]
    # !!!!!!!!!!!!!!!!
    # model.cuda()
    #
    # 一个BCEloss
    # loss_BCE = torch.nn.BCEWithLogitsLoss()

    # print("75")
    params = net.get_parameters()
    # 优化器
    optimizer = nn.Adam(params, lr)

    # 定义loss
    loss = StructureLoss()
    net_with_loss = MyWithLossCell(net, loss)
    # train_net = nn.TrainOneStepCell(net_with_loss, optimizer)
    train_net = net_with_loss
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
    metrics = {
        'Fbeta': nn.Fbeta(1),
        'loss': nn.Loss(),
        'MAE': nn.MAE()
    }

    # 定义model
    model = mindspore.Model(network=train_net,
                  loss_fn=None,
                  optimizer=optimizer,
                  metrics=metrics,
                  eval_network=train_net,
                  )
    print("Let's go!")
    # model.fit(2, train_dataset=train_loader, valid_dataset=test_loader, callbacks=cb)
    #
    # print("model.train")
    model.train(opt.epoch, train_dataset=train_loader, callbacks=cb)
    print("program ends")




class MyWithLossCell(nn.Cell):
    def __init__(self, backbone, loss_fn):
        super(MyWithLossCell, self).__init__(auto_prefix=False)
        self._backbone = backbone
        self._loss_fn = loss_fn

    def construct(self, x, y, label):
        out = self._backbone(x, y)
        return self._loss_fn(out, label)

    @property
    def backbone_network(self):
        return self._backbone


# class print_inf(mindspore.Callback):
#     def __init__(self, run_time):
#         super(print_inf, self).__init__()
#         self.run_time = run_time * 60
#
#     def on_train_begin(self, run_context):
#         cb_params = run_context.original_args()
#         cb_params.init_time = time.time()
#
#     def on_train_step_end(self, run_context):
#         cb_params = run_context.original_args()
#         step_num = cb_params.cur_step_num
#         print(" step: ", step_num)
#
#     def epoch_end(self, run_context):
#         cb_params = run_context.original_args()
#         epoch_num = cb_params.cur_epoch_num
#         step_num = cb_params.cur_step_num
#         loss = cb_params.net_outputs
#         print("epoch: ", epoch_num, " step: ", step_num, " loss: ", loss)





if __name__ == '__main__':
    dif_train()
