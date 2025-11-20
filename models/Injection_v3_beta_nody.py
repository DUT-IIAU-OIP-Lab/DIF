import mindspore
import mindspore.ops as ops
import mindspore.nn as nn
import numpy as np
from models.BaseBlocks import BasicConv_PRelu
from models.denselayer import DenseLayer
from models.dysp import dyspatial_module
from models.pixel_unshuffle import PixelUnShuffle
# from models.se import SELayer

'''
添加了更多的卷积，再dy后面都加上3x3卷积
'''


class Injection(nn.Cell):
    def __init__(self, in_channel, out_channel, layer_num, hidden_channels=32):
        '''
        :param in_channel: 输入通道数对齐layerX
        :param out_channel: 输出通道数
        :param layer_num: 第几层
        :param hidden_channels: 内部的通道数
        '''
        super(Injection, self).__init__()
        # channels
        scales = {0: 1, 1: 2, 2: 4, 3: 8, 4: 16, 5: 32}
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.hidden_channels = hidden_channels
        self.layer_num = layer_num
        self.scale = scales[self.layer_num]
        # dense layer

        self.dense_1 = DenseLayer(self.hidden_channels, self.hidden_channels)
        self.dense_2 = DenseLayer(self.hidden_channels, self.hidden_channels)
        # transpose
        self.transpose_depth = BasicConv_PRelu(3, 16, kernel_size=1)

        self.transpose_shuffle = BasicConv_PRelu(16 * self.scale * self.scale, self.hidden_channels, 1)
        self.transpose_down = BasicConv_PRelu(self.in_channel, self.hidden_channels, 1)

        self.transpose_up = BasicConv_PRelu(self.hidden_channels, self.out_channel, 1)

        # normal conv
        self.shuffle_pre = BasicConv_PRelu(16, 16, kernel_size=3, padding=1)
        self.shuffle_post = BasicConv_PRelu(self.hidden_channels, self.hidden_channels, kernel_size=3, padding=1)
        self.fuse_1 = BasicConv_PRelu(self.hidden_channels, self.hidden_channels, kernel_size=3, padding=1)
        self.fuse_2 = BasicConv_PRelu(self.hidden_channels, self.hidden_channels, kernel_size=3, padding=1)

        # dy conv
        # self.dysp = dyspatial_module(self.hidden_channels,self.hidden_channels,self.hidden_channels)
        # self.dysp_dp = dyspatial_module(self.hidden_channels,self.hidden_channels,self.hidden_channels)
        # self.att = SELayer(self.hidden_channels)
        # self.att_depth = SELayer(self.hidden_channels)
        # pixelUnshuffle
        self.pixel_unshuffle = PixelUnShuffle(self.scale)
        self.shape = mindspore.ops.shape
        self.matmul = mindspore.numpy.matmul

    def construct(self, layerX, depth):
        # print(self.shape(depth))
        # N, C, H, W = layerX.size()
        # down
        layerX_down = self.transpose_down(layerX)

        # depth
        depth_up = self.transpose_depth(depth)
        depth_up = self.shuffle_pre(depth_up)
        print(self.shape(depth_up))
        # pixelshuffle
        depth_up = self.pixel_unshuffle(depth_up)
        depth_resize = self.transpose_shuffle(depth_up)
        depth_resize = self.shuffle_post(depth_resize)
        # stage 1
        fuse_fea = self.dense_1(depth_resize + layerX_down)  # 我觉得应该在dense之前加
        depth_fine = fuse_fea*depth_resize
        depth_fine = self.fuse_1(depth_fine)
        # stage 2
        fuse_fea_2 = self.dense_2(depth_fine + layerX_down)
        layerX_fine = fuse_fea_2*layerX_down
        layerX_fine = self.fuse_2(layerX_fine)
        # up
        out_fea = self.transpose_up(layerX_fine)

        return out_fea


if __name__ == "__main__":
    zeros = ops.Zeros()
    layer3 = zeros((1, 512, 32, 32), mindspore.float32)
    depth = zeros((1, 3, 256, 256), mindspore.float32)
    print(mindspore.ops.shape(layer3))
    print(mindspore.ops.shape(depth))
    # x = Tensor(np.ones([10, 33, 34, 35]), mindspore.float32)
    # weight = Tensor(np.zeros([32, 33, 3, 3]), mindspore.float32)
    # conv2d = ops.Conv2D(out_channel=32, kernel_size=3)
    # output = conv2d(x, weight)
    # print(output.shape)

    module = Injection(512, 512, 3, 32)

    out = module(layer3, depth)
    print(out)
    # total_paramters = sum([np.prod(p.size()) for p in module.parameters()])
    # print('Total network parameters: ' + str(total_paramters/1e6)+"M")
    print("program done")
