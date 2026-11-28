from mmdet.registry import HOOKS
from mmengine.hooks import Hook
from mmengine.hooks.hook import DATA_BATCH

import torch
import cv2

@HOOKS.register_module()
class CheckDataHook(Hook):
    def __init__(self):
        super(CheckDataHook).__init__()

    
    def before_train_iter(self, runner, batch_idx: int, data_batch: DATA_BATCH = None) -> None:
        img=data_batch
        
        label=data_batch
        
        return super().before_train_iter(runner, batch_idx, data_batch)