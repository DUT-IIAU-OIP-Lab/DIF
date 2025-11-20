import mindspore
import mindspore.nn as nn
import mindspore.ops as ops
import numpy as np
from models.resnet_dilation import resnet50
from models.BaseBlocks import BasicConv_PRelu
from models.rfb import RFB
from models.Injection_v3_beta_nody import Injection
from mindspore.numpy import tile
# from models.se_att import SqueezeExcite
# from PixelUnshuffle import PixelUnshuffle
import os

# os.environ['CUDA_VISIBLE_DEVICES'] = '0'

'''
这个其实是一个2stage的动态卷积的版本,加上一个PixelUnshuffle试试,缩减通道的版本
depth提取之后加个卷积
这个v3的模块另外写版本
这是之前表现最好的一次935的
在表现比较好的v36上进行提升的版本
这个是在234层inject的
'''


class conbine_feature(nn.Cell):
    def __init__(self, hiddenchannel):
        super(conbine_feature, self).__init__()
        self.hiddenchannel = hiddenchannel
        self.up2_high = DilatedParallelConvBlockD2(self.hiddenchannel, 16)  # 32 16
        self.up2_low = nn.Conv2d(256, 16, 1, stride=1, padding=0, has_bias=False,pad_mode="pad")  # res 256 vgg 128
        self.up2_bn2 = nn.BatchNorm2d(16)
        # self.up2_act = nn.PReLU(16)
        self.up2_act = nn.ReLU()
        self.refine = nn.SequentialCell(nn.Conv2d(16, 16, 3, padding=1, has_bias=False, pad_mode="pad"),
                                        nn.BatchNorm2d(16), nn.ReLU())

    def construct(self, low_fea, high_fea):
        high_fea = self.up2_high(high_fea)  # c 16
        low_fea = self.up2_bn2(self.up2_low(low_fea))  # c 16
        refine_feature = self.refine(self.up2_act(high_fea + low_fea))  # 卷积层
        return refine_feature


class DilatedParallelConvBlockD2(nn.Cell):  # 表面像是降通道的
    def __init__(self, nIn, nOut, add=False):
        super(DilatedParallelConvBlockD2, self).__init__()
        n = int(np.ceil(nOut / 2.))  # 向上取整数
        # n2 = nOut - n  # 这个不就是减去了一半
        # 这里有个问题是既然是降低了，为什么还要按照通道分开，这里没有提到
        self.conv0 = nn.Conv2d(nIn, nOut, 1, stride=1, padding=0, dilation=1, has_bias=False, pad_mode="pad")
        self.conv1 = nn.Conv2d(n, n, 3, stride=1, padding=1, dilation=1, has_bias=False, pad_mode="pad")
        self.conv2 = nn.Conv2d(n, n, 3, stride=1, padding=2, dilation=2, has_bias=False, pad_mode="pad")  # 降低了维度

        self.bn = nn.BatchNorm2d(nOut)
        # self.act = nn.PReLU(nOut)
        self.add = add

        self.split = ops.Split(1, 2)
        self.cat = ops.Concat(1)

    # 在通道上进行不同的空洞操作类似于八度卷积吗
    def construct(self, input):
        in0 = self.conv0(input)  # 先改通道
        in1, in2 = self.split(in0)  # 按照通道数分块
        b1 = self.conv1(in1)  # 空洞率1
        b2 = self.conv2(in2)  # 空洞率2
        output = self.cat((b1, b2))

        if self.add:
            output = input + output
        output = self.bn(output)
        # output = self.act(output) # 为什么不加relu了

        return output


class DualFastnet(nn.Cell):
    def __init__(self, hiddenchannel=128):  # ,down_factor=4
        super(DualFastnet, self).__init__()
        # num_of_feat = 512
        # 这里是两个encoder
        self.Res50_rgb = resnet50(pretrained=True, output_stride=16, input_channels=3)
        # transfor
        # self.tranposelayer_rgb3 = BasicConv_PRelu(512,32,1)
        # self.tranposelayer_rgb4 = BasicConv_PRelu(1024,32,1)
        # self.tranposelayer_rgb5 = BasicConv_PRelu(2048,32,1)

        self.hidden = hiddenchannel
        # rfb
        self.tranposelayer_rgb3 = RFB(512, self.hidden)
        self.tranposelayer_rgb4 = RFB(1024, self.hidden)
        self.tranposelayer_rgb5 = RFB(2048, self.hidden)

        # fuse
        self.fuse_fea = BasicConv_PRelu(self.hidden, self.hidden, 3, 1)
        # decoder b
        self.combine = conbine_feature(self.hidden)
        # Drop这里有什么用
        self.SegNIN = nn.Conv2d(16, 1, kernel_size=1, has_bias=False,pad_mode="pad")

        # Injection
        self.inject_2 = Injection(256, 256, 2, 96)
        self.inject_3 = Injection(512, 512, 3, 96)
        self.inject_4 = Injection(1024, 1024, 4, 96)
        # self.inject_5 = Injection(2048,2048,5)

        self.resize_bilinear = nn.ResizeBilinear()
        self.shape = mindspore.ops.shape
        self.tile = mindspore.numpy.tile
        self.transpose = mindspore.Tensor.transpose

    def construct(self, rgb, depth):
        # 这里和depth的输入有关，输入乘3
        # shape = mindspore.ops.Shape()
        print(self.shape(depth))
        n, c, h, w = self.shape(depth)
        depth = depth.view(n, h, w, 1)
        depth = self.tile(depth, (1,1,1,3))
        # depth = depth.repeat(1, 1, 1, 3)
        depth = depth.transpose((0,3,1, 2))
        # depth = depth.transpose((3, 2))

        # ------------------encoder------------------

        # rgb net
        block0 = self.Res50_rgb.conv1(rgb)
        block0 = self.Res50_rgb.bn1(block0)
        block0 = self.Res50_rgb.relu(block0)  # 256x256
        block0 = self.Res50_rgb.maxpool(block0)  # 128x128
        frist_rgb = self.Res50_rgb.layer1(block0)  # 64x64
        # Injection
        conv2_rgb_inject = self.inject_2(frist_rgb, depth)
        conv3_rgb = self.Res50_rgb.layer2(conv2_rgb_inject + frist_rgb)  # 32x32
        # Injection
        conv3_rgb_inject = self.inject_3(conv3_rgb, depth)

        conv4_rgb = self.Res50_rgb.layer3(conv3_rgb_inject + conv3_rgb)  # 16x16
        # Injection
        conv4_rgb_inject = self.inject_4(conv4_rgb, depth)
        conv5_rgb = self.Res50_rgb.layer4(conv4_rgb_inject + conv4_rgb)  # 8x8

        # Injection
        # conv5_rgb_inject = self.inject_5(conv5_rgb,depth)

        # ------------------decoder------------------

        # transpose
        conv3_rgb_new = self.tranposelayer_rgb3(conv3_rgb)
        conv4_rgb_new = self.tranposelayer_rgb4(conv4_rgb)
        conv5_rgb_new = self.tranposelayer_rgb5(conv5_rgb)

        # 融合特征
        # 上采成一个大小

        conv5_rgb_up = self.resize_bilinear(conv5_rgb_new, size=(conv3_rgb.shape[-2], conv3_rgb.shape[-1]))
        conv4_rgb_up = self.resize_bilinear(conv4_rgb_new, size=(conv3_rgb.shape[-2], conv3_rgb.shape[-1]))
        conv5_fused = conv3_rgb_new + conv4_rgb_up + conv5_rgb_up
        conv5_final = self.fuse_fea(conv5_fused)
        # 上采样
        # rgb decoder
        rgb_final = self.resize_bilinear(conv5_final, size=(frist_rgb.shape[-2], frist_rgb.shape[-1]),
                                         align_corners=False)
        rgb_final = self.combine(frist_rgb, rgb_final)  # 1/8

        rgb_final = self.resize_bilinear(self.SegNIN(rgb_final), size=(rgb.shape[-2], rgb.shape[-1]),
                                         align_corners=False)

        return rgb_final


if __name__ == "__main__":
    mindspore.set_context(device_target='Ascend', device_id=0)
    # from torchstat import stat
    zeros = ops.Zeros()
    a = zeros((1, 3, 256, 256), mindspore.float32)
    b = zeros((1, 1, 256, 256), mindspore.float32)
    # print(a.shape)
    # print(a.shape[1])
    # print(a.shape[-1:])
    # print(a.shape[-2:])
    # print(a.shape[:-1])
    # print(a.shape[:2:])
    # print(a.shape[-2])

    mobile = DualFastnet()

    # print("rgb shape:")
    c = mobile(a, b)
    print("depth_shape:")
    print(c.shape)
    # print(c.shape)
    # total_paramters = sum([np.prod(p.shape) for p in mobile.parameters()])
    # print('Total network parameters: ' + str(total_paramters / 1e6) + "M")
    # print("program done")
