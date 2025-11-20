import mindspore
import mindspore.nn as nn
import mindspore.ops as ops
import mindspore.numpy as np
from mindspore.ops import Tensor


# def pixel_unshuffle(input, downscale_factor):
#     '''
#     input: batchSize * c * k*w * k*h
#     downscale_factor: k
#     batchSize * c * k*w * k*h -> batchSize * k*k*c * w * h
#     '''
#     c = input.shape[1]
#     zeros = ops.Zeros()
#     kernel = zeros((downscale_factor * downscale_factor * c, 1, downscale_factor, downscale_factor),mindspore.float32)
#     for y in range(downscale_factor):
#         for x in range(downscale_factor):
#             kernel[x + y * downscale_factor::downscale_factor * downscale_factor, 0, y, x] = 1
#         conv2d = ops.Conv2D(out_channel=downscale_factor * downscale_factor * c,kernel_size=1,stride=downscale_factor, groups = c)
#     return conv2d(input, kernel)
#
# class Pixel_UnShuffle(nn.Cell):
#     def __init__(self, downscale_factor):
#         super(Pixel_UnShuffle, self).__init__()
#         self.downscale_factor = downscale_factor
#
#     def construct(self, input):
#         '''
#         input: batchSize * c * k*w * k*h
#         downscale_factor: k
#         batchSize * c * k*w * k*h -> batchSize * k*k*c * w * h
#         '''
#         return pixel_unshuffle(input, self.downscale_factor)


class PixelUnShuffle(nn.Cell):
    def __init__(self, downscale_factor):
        super(PixelUnShuffle, self).__init__()
        self.zeros = ops.Zeros()
        self.downscale_factor = downscale_factor
        self.mindspore = mindspore
        self.ops = mindspore.ops

    def construct(self, input):
        '''
        input: batchSize * c * k*w * k*h
        downscale_factor: k
        batchSize * c * k*w * k*h -> batchSize * k*k*c * w * h
        '''
        c = input.shape[1]
        downscale_factor = self.downscale_factor
        kernel = self.zeros((downscale_factor * downscale_factor * c, 1, downscale_factor, downscale_factor),
                            self.mindspore.float32)
        for y in range(downscale_factor):
            for x in range(downscale_factor):
                kernel[x + y * downscale_factor::downscale_factor * downscale_factor, 0, y, x] = 1
        conv2d = self.ops.Conv2D(out_channel=downscale_factor * downscale_factor * c, kernel_size=downscale_factor,
                                 stride=downscale_factor, group=c, pad_mode="pad")

        conv = conv2d(input, kernel)
        return conv


if __name__ == "__main__":
    mindspore.set_context(device_target='Ascend', device_id=0, mode=1)
    zeros = ops.Zeros()
    a = zeros((12, 3, 256, 256), mindspore.float32)
    print(a.shape)
    pixel_shuffle = PixelUnShuffle(2)
    b = pixel_shuffle(a)
    print(b.shape)
    # x = Tensor(np.ones([10, 33, 34, 35]), mindspore.float32)
    # weight = Tensor(np.zeros([32, 33, 3, 3]), mindspore.float32)
    # conv2d = ops.Conv2D(out_channel=32, kernel_size=3)
    # output = conv2d(x, weight)
    # print(output.shape)
