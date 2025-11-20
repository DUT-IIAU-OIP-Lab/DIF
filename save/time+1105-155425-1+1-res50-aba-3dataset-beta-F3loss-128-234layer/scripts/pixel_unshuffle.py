import mindspore
import mindspore.nn as nn


def pixel_unshuffle(input, downscale_factor):
    '''
    input: batchSize * c * k*w * k*h
    downscale_factor: k
    batchSize * c * k*w * k*h -> batchSize * k*k*c * w * h
    '''
    c = input.shape[1]
    kernel = mindspore.ops.Zeros(size=[downscale_factor * downscale_factor * c, 1, downscale_factor, downscale_factor],
                                 device=input.device)
    for y in range(downscale_factor):
        for x in range(downscale_factor):
            kernel[x + y * downscale_factor::downscale_factor * downscale_factor, 0, y, x] = 1
    return mindspore.ops.Conv2D(input, kernel, stride=downscale_factor, groups=c)


class PixelUnShuffle(nn.Cell):
    def __init__(self, downscale_factor):
        super(PixelUnShuffle, self).__init__()
        self.downscale_factor = downscale_factor

    def construct(self, x):
        '''
        input: batchSize * c * k*w * k*h
        downscale_factor: k
        batchSize * c * k*w * k*h -> batchSize * k*k*c * w * h
        '''
        return pixel_unshuffle(x, self.downscale_factor)
