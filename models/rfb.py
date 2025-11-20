import mindspore.ops as ops
import mindspore.nn as nn
from models.BaseBlocks import BasicConv2d

'''
原版的RFB
'''


class RFB(nn.Cell):
    # RFB-like multi-scale module
    def __init__(self, in_channel, out_channel):
        super(RFB, self).__init__()
        self.relu = nn.ReLU()
        self.branch0 = BasicConv2d(in_channel, out_channel, 1)
        self.branch1 = nn.SequentialCell(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 3), padding=(0, 0, 1, 1)),
            BasicConv2d(out_channel, out_channel, kernel_size=(3, 1), padding=(1, 1, 0, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=3, dilation=3)
        )
        self.branch2 = nn.SequentialCell(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 5), padding=(0, 0, 2, 2)),
            BasicConv2d(out_channel, out_channel, kernel_size=(5, 1), padding=(2, 2, 0, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=5, dilation=5)
        )

        self.conv_cat = BasicConv2d(3 * out_channel, out_channel, 3, padding=1)
        self.conv_res = BasicConv2d(in_channel, out_channel, 1)

        self.cat = ops.Concat(1)

    def construct(self, x):
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        x2 = self.branch2(x)

        x_cat = self.conv_cat(self.cat((x0, x1, x2)))

        x = self.relu(x_cat + self.conv_res(x))
        return x
