import torch
import torch.nn as nn
from mmengine.model import BaseModule


class DirectFuseLayer(BaseModule):
    def __init__(self, init_cfg: dict | list[dict] | None = None):
        super().__init__(init_cfg)

    def forward(self, input1, input2):

        return input1 * input2


class HardFuseLayer(BaseModule):
    def __init__(self, multiple_ratio=0.5, init_cfg: dict | list[dict] | None = None):
        super().__init__(init_cfg)
        # self.multiple_ratio=nn.Parameter(torch.tensor([1],dtype=torch.float32))
        self.multiple_ratio = multiple_ratio

    def forward(self, input1, input2):

        return input1 * input2 * self.multiple_ratio


class HardMultiFuseLayer(BaseModule):
    def __init__(self, multiple_ratio=0.5, init_cfg: dict | list[dict] | None = None):
        super().__init__(init_cfg)
        # self.multiple_ratio=nn.Parameter(torch.tensor([1],dtype=torch.float32))
        self.multiple_ratio = multiple_ratio

    def forward(self, input1, input2):

        return input1 * input2 * self.multiple_ratio + input1 * (1.0 - input2) * (
            1 - self.multiple_ratio
        )


class ResHardFuseLayer(BaseModule):
    def __init__(self, multiple_ratio=0.5, init_cfg: dict | list[dict] | None = None):
        super().__init__(init_cfg)
        # self.multiple_ratio=nn.Parameter(torch.tensor([1],dtype=torch.float32))
        self.multiple_ratio = multiple_ratio

    def init_weights(self):
        self.multiple_ratio = 0.5
        return super().init_weights()

    def forward(self, input1, input2):

        return input1 * input2 * self.multiple_ratio + input1


class ResHardMultiFuseLayer(BaseModule):
    def __init__(self, multiple_ratio=0.5, init_cfg: dict | list[dict] | None = None):
        super().__init__(init_cfg)
        # self.multiple_ratio=nn.Parameter(torch.tensor([1],dtype=torch.float32))
        self.multiple_ratio = multiple_ratio

    def init_weights(self):
        self.multiple_ratio = 0.5
        return super().init_weights()

    def forward(self, input1, input2):

        return (
            input1 * input2 * self.multiple_ratio
            + input1 * (1.0 - input2) * (1 - self.multiple_ratio)
            + input1
        )


class SoftFuseLayer(BaseModule):
    def __init__(
        self, multiple_ratio_init=0.5, init_cfg: dict | list[dict] | None = None
    ):
        super().__init__(init_cfg)
        self.multiple_ratio = nn.Parameter(torch.FloatTensor([multiple_ratio_init]))

    def forward(self, input1, input2):

        return input1 * input2 * self.multiple_ratio


class SoftMultiFuseLayer(BaseModule):
    def __init__(
        self, multiple_ratio_init=0.5, init_cfg: dict | list[dict] | None = None
    ):
        super().__init__(init_cfg)
        self.multiple_ratio = nn.Parameter(torch.FloatTensor([multiple_ratio_init]))

    def forward(self, input1, input2):

        return input1 * input2 * self.multiple_ratio + input1 * (1.0 - input2) * (
            1 - self.multiple_ratio
        )


class ResSoftFuseLayer(BaseModule):
    def __init__(
        self, multiple_ratio_init=0.5, init_cfg: dict | list[dict] | None = None
    ):
        super().__init__(init_cfg)
        self.multiple_ratio = nn.Parameter(torch.FloatTensor([multiple_ratio_init]))

    def forward(self, input1, input2):

        return input1 * input2 * self.multiple_ratio + input1 * (1.0 - input2) * (
            1 - self.multiple_ratio
        )


class ResSoftMultiFuseLayer(BaseModule):
    def __init__(
        self, multiple_ratio_init=0.5, init_cfg: dict | list[dict] | None = None
    ):
        super().__init__(init_cfg)
        self.multiple_ratio = nn.Parameter(torch.FloatTensor([multiple_ratio_init]))

    def forward(self, input1, input2):

        return (
            input1 * input2 * self.multiple_ratio
            + input1 * (1.0 - input2) * (1 - self.multiple_ratio)
            + input1
        )


class LearnableFuseLayer(BaseModule):
    def __init__(self, alpha=0.5, beta=0.5, init_cfg: dict | list[dict] | None = None):
        super().__init__(init_cfg)
        self.alpha = nn.Parameter(torch.FloatTensor([alpha]))
        self.beta = nn.Parameter(torch.FloatTensor([beta]))

    def forward(self, input1, input2):

        return input1 * input2 * self.alpha + input1 * (1.0 - input2) * self.beta


class GateFuseLayer(BaseModule):
    def __init__(
        self, multiple_ratio_init=0.5, init_cfg: dict | list[dict] | None = None
    ):
        super().__init__(init_cfg)
        self.multiple_ratio = nn.Parameter(torch.FloatTensor([multiple_ratio_init]))

    def forward(self, input1, input2):

        return input1 * input2 * self.multiple_ratio + input1 * (1.0 - input2) * (
            1 - self.multiple_ratio
        )
