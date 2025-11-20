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
def main():
    global writer1
    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch', type=int, default=25, help='epoch number')
    parser.add_argument('--warmup_epochs', type=int, default=1, help='epoch number')
    parser.add_argument('--lr', type=float, default=1e-4, help='learning rate')
    parser.add_argument('--lr_end', type=float, default=1e-5, help='learning rate')
    parser.add_argument('--batchsize', type=int, default=48, help='training batch size')  # 48 感觉56好点
    parser.add_argument('--trainsize', type=int, default=128, help='training dataset size')  # 256
    parser.add_argument('--clip', type=float, default=0.5, help='gradient clipping margin')
    parser.add_argument('--numworkers', type=int, default=1, help='the number of workers')  # 设置为2不容易报错
    parser.add_argument('--testflage', type=bool, default=False, help='if the test stage, do no saving')
    parser.add_argument('--save_checkpoint', type=bool, default=True, help='true: save the ck for each checkpoint')
    parser.add_argument('--save_checkpoint_epochs', type=int, default=1, help='save ck per epochs')
    parser.add_argument('--pre_trained', type=str, default=None, help='Pretrained checkpoint path')
    # 多卡
    # parser.add_argument('--local_rank', type=int, default=0)
    # print("47")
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
    dataset = 'DUT-RGBD'
    testing_root = 'data/testSets/' + dataset + '/test_data/images/'
    testgt_root = 'data/testSets/' + dataset + '/test_data/gts/'
    testdp_root = 'data/testSets/' + dataset + '/test_data/depths/'
    # 训练集合
    depth_root = 'data/train_depth/'
    image_root = 'data/train_images/'
    gt_root = 'data/train_masks/'
    print("97")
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
        config_ck = CheckpointConfig(save_checkpoint_steps=opt.save_checkpoint_epochs * step_size,
                                     keep_checkpoint_max=10)
        ckpt_cb = ModelCheckpoint(prefix="DIF", directory=opt.save, config=config_ck)
        cb += [ckpt_cb]
    cb += [print_inf]
    # !!!!!!!!!!!!!!!!
    # model.cuda()
    #
    # 一个BCEloss
    # loss_BCE = torch.nn.BCEWithLogitsLoss()

    #定义loss
    loss = StructureLoss()

    # print("75")
    params = net.get_parameters()
    # 优化器
    optimizer = nn.Adam(params, opt.lr)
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
    metric1 = nn.Fbeta(1)
    metric2 = nn.MAE()

    #定义model
    model = Model(net,
                  loss_fn=loss,
                  optimizer=optimizer,
                  metrics={metric1,metric2},
                  amp_level="O2",
                  keep_batchnorm_fp32=False)

    print("Let's go!")
    model.train(opt.epoch, train_loader, callbacks=cb,
                sink_size=train_samples, dataset_sink_mode=False)

    # best_F_measure_rgb = 0
    # cor_mae_rgb = 0
    # cor_sm_rgb = 0
    # cor_ep_rgb = 0
    # try:
    #     for epoch in range(1, opt.epoch):
    #         # utils.adjust_lr(optimizer, opt.lr, epoch, opt.decay_rate, opt.decay_epoch)
    #         # 训练
    #
    #         train(train_loader, model, optimizer, epoch, opt, lr_scheduler, writer1, train_samples, opt.batchsize)
    #         # compute F-measure mae
    #         # if epoch >= 10:
    #         if (opt.testflage == False):
    #             logging.info("compute F-measure mae")
    #         else:
    #             print("compute F-measure mae")
    #         # predict = output.sigmoid().data.cpu().numpy()
    #         # 测试
    #         F_measure_rgb, mae_rgb, S_measure_rgb = test(model, epoch, opt, test_samples,
    #                                                      test_loader)  # F_measure_rgb, mae_rgb = test(model) #
    #
    #         # logging.info("RGB: F-measure-:{:.4f},  MAE:{:.4f}, Depth: F-measure-:{:.4f},  MAE:{:.4f} ".format(F_measure_rgb, mae_rgb,F_measure_depth,mae_depth))
    #         if (opt.testflage == False):
    #             logging.info(
    #                 "Epoch:{},F-measure-:{:.4f},  MAE:{:.4f}, S-measure:{:.4f} ".format(epoch, F_measure_rgb, mae_rgb,
    #                                                                                     S_measure_rgb))
    #         else:
    #             print(
    #                 "Epoch:{}, F-measure-:{:.4f},  MAE:{:.4f}, S-measure:{:.4f} ".format(epoch, F_measure_rgb, mae_rgb,
    #                                                                                      S_measure_rgb))
    #         if F_measure_rgb > best_F_measure_rgb:
    #             best_F_measure_rgb = F_measure_rgb
    #             cor_mae_rgb = mae_rgb
    #             cor_sm_rgb = S_measure_rgb
    #             cor_ep_rgb = epoch
    #             if (opt.testflage == False):
    #                 logging.info(
    #                     "Best F-measure:{:.4f}, correspond MAE:{:.4f},correapond S-measure:{:.4f}, correspond EPOCH:{} ".format(
    #                         best_F_measure_rgb, cor_mae_rgb, cor_sm_rgb, cor_ep_rgb))
    #             else:
    #                 print(
    #                     "Best F-measure:{:.4f}, correspond MAE:{:.4f},correapond S-measure:{:.4f}, correspond EPOCH:{} ".format(
    #                         best_F_measure_rgb, cor_mae_rgb, cor_sm_rgb, cor_ep_rgb))
    #             if (opt.testflage == False):
    #                 utils.save(model, os.path.join(opt.save, 'best_epoch.pth'))
    #         # 打印学习率
    #         # print(optimizer.state_dict()['param_groups'][0]['lr'])
    #     if (opt.testflage == False):
    #         logging.info(
    #             "Best RGB: F-measure:{:.4f}, correspond MAE:{:.4f},correapond S-measure:{:.4f}, correspond EPOCH:{} ".format(
    #                 best_F_measure_rgb, cor_mae_rgb, cor_sm_rgb, cor_ep_rgb))
    #     else:
    #         print(
    #             "Best RGB: F-measure:{:.4f}, correspond MAE:{:.4f},correapond S-measure:{:.4f}, correspond EPOCH:{} ".format(
    #                 best_F_measure_rgb, cor_mae_rgb, cor_sm_rgb, cor_ep_rgb))
    #
    # except KeyboardInterrupt:
    #     if (opt.testflage == False):
    #         logging.info(
    #             "\nBest RGB: F-measure:{:.4f}, correspond MAE:{:.4f},correapond S-measure:{:.4f}, correspond EPOCH:{} ".format(
    #                 best_F_measure_rgb, cor_mae_rgb, cor_sm_rgb, cor_ep_rgb))
    #     else:
    #         print(
    #             "Best RGB: F-measure:{:.4f}, correspond MAE:{:.4f},correapond S-measure:{:.4f}, correspond EPOCH:{} ".format(
    #                 best_F_measure_rgb, cor_mae_rgb, cor_sm_rgb, cor_ep_rgb))


class print_inf(mindspore.Callback):
    def step_end(self, run_context):
        cb_params = run_context.original_args()
        print("step_num: ", cb_params.cur_step_num)


# def train(train_loader, model, optimizer, epoch, opt, lr_scheduler, writer1, train_samples, batchsize):
#     model.set_train()
#     sum_loss = 0.0
#     # torch.backends.cudnn.benchmark = True
#     # 在每个train里都加一个就可以防止 cuda的错误
#     # os.environ['CUDA_VISIBLE_DEVICES'] = gpusetting
#     loop = tqdm(enumerate(train_loader), total=train_loader.get_dataset_size(), leave=True, unit='images', ncols=75)
#     loop.set_description('{} Epoch [{:03d}/{:03d}]'.format(datetime.now().replace(microsecond=0), epoch, opt.epoch))
#     for i, pack in loop:
#         optimizer.zero_grad()
#         print("201")
#         images, depth, gts, _ = pack
#
#         # 放到变量里，这个是不是之后被弃用了
#         images = Variable(images)
#         depth = Variable(depth)
#         gts = Variable(gts)
#         # 放到cuda里
#         images = images.cuda(non_blocking=True)
#         depth = depth.cuda(non_blocking=True)
#         gts = gts.cuda(non_blocking=True)
#
#         # gts = gts.unsqueeze(1)
#
#         # 这里和depth的输入有关，输入乘3
#         n, c, h, w = depth.size()
#         depth = depth.view(n, h, w, 1).repeat(1, 1, 1, 3)
#         depth = depth.transpose(3, 1)
#         depth = depth.transpose(3, 2)
#
#         # 模型输入两个input
#         # with torch.cuda.amp.autocast():
#         predic_rgb = model(images.cuda(), depth.cuda())
#         # 调用loss
#         # rgb_loss = loss_BCE(predic_rgb, gts)
#         rgb_loss = structure_loss(predic_rgb, gts)
#         # rgb_loss = structure_loss(predic_rgb, gts)
#         # 这是用来算总loss的
#         sum_loss += rgb_loss
#
#         rgb_loss.backward()  # 一起回传
#         # scaler.scale(rgb_loss).backward()
#
#         utils.clip_gradient(optimizer, opt.clip)
#         optimizer.step()
#         # scaler.step(optimizer)
#         # scaler.update()
#         # optimizer.step()
#         lr_scheduler.step(epoch)
#
#         loop.set_postfix_str('Loss: {:.4f}'.format(rgb_loss.data))
#
#     if (opt.testflage == False):
#         logging.info('sum loss:{:.4f}'.format(sum_loss.data))
#     else:
#         print('sum loss:{:.4f}'.format(sum_loss.data))
#     if (opt.testflage == False and opt.save_ck):
#         writer1.add_scalar('Train_Loss', sum_loss / train_samples, global_step=epoch)  # i这里是epoch
#         save_path = os.path.join(opt.save, 'checkpoint/')
#         if not os.path.exists(save_path):
#             os.makedirs(save_path)
#         if (epoch + 1) % 1 == 0:
#             mindspore.save_checkpoint(model.state_dict(), save_path + '%d' % epoch + '.pth')
#
#
# def test(model, epoch, opt, test_samples, test_loader):
#     model.eval()
#     sum_loss = 0.0
#     # 测量
#     cal_fm = CalFM(num=test_samples)  # cal是一个对象
#     cal_mae = CalMAE(num=test_samples)
#     cal_sm = CalSM(num=test_samples)
#     for step, packs in enumerate(test_loader):
#
#         input, depth, target, _ = packs
#         input = input.cuda(non_blocking=True)
#         target = target.cuda(non_blocking=True)
#         depth = depth.cuda(non_blocking=True)
#         # target = target.unsqueeze(1)
#         n, c, h, w = depth.size()
#         depth = depth.view(n, h, w, 1).repeat(1, 1, 1, 3)
#         depth = depth.transpose(3, 1)
#         depth = depth.transpose(3, 2)
#
#         # torch.no_grad() 是一个上下文管理器，被该语句 wrap 起来的部分将不会track 梯度。
#
#         output_rgb = mindspore.ops.stop_gradient(model(input.cuda(), depth.cuda()))
#         sum_loss += mindspore.ops.stop_gradient(structure_loss(output_rgb.detach(), target))
#         # sum_loss += loss_BCE(output_rgb.detach(), target)
#         output_rgb = mindspore.ops.stop_gradient(mindspore.ops.Squeeze(output_rgb, 1))
#
#         predict_rgb = output_rgb.sigmoid().cpu().detach().numpy()
#         target = target.data.cpu().squeeze().numpy()
#         for i in range(target.shape[0]):
#             max_pred_array = predict_rgb[i].max()
#             min_pred_array = predict_rgb[i].min()
#             if max_pred_array == min_pred_array:
#                 predict_rgb[i] = predict_rgb[i] / 255
#             else:
#                 predict_rgb[i] = (predict_rgb[i] - min_pred_array) / (max_pred_array - min_pred_array)
#
#             cal_fm.update(predict_rgb[i], target[i])
#             cal_mae.update(predict_rgb[i], target[i])
#             cal_sm.update(predict_rgb[i], target[i])
#
#     _, maxf, mmf, _, _ = cal_fm.show()
#     mae = cal_mae.show()
#     sm = cal_sm.show()
#     if (opt.testflage == False):
#         writer1.add_scalar('F-measure', mmf, global_step=epoch)
#         writer1.add_scalar('MAE', mae, global_step=epoch)
#         writer1.add_scalar('S-measure', sm, global_step=epoch)
#         writer1.add_scalar('Test_loss', (sum_loss / test_samples), global_step=epoch)
#     return mmf, mae, sm


if __name__ == '__main__':
    main()
