"""kaist: box-local polarity inversion around the ring mean (method). Only one train transform is inserted after LoadAnnotations."""
_base_ = './kaist_baseline.py'
custom_imports = dict(imports=_base_.custom_imports['imports'] +
                      ['projects.datasets.transforms.thermal_polarity'],
                      allow_failed_imports=False)
scales = [(480, 1333), (512, 1333), (544, 1333), (576, 1333), (608, 1333), (640, 1333),
          (672, 1333), (704, 1333), (736, 1333), (768, 1333), (800, 1333)]
train_dataloader = dict(dataset=dict(pipeline=[
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='ThermalBoxPolarityInversion', prob=.5, box_prob=.5, ring=.5, feather=.15, min_size=8, labels=(0,)),
    dict(type='RandomFlip', prob=0.5),
    dict(type='RandomChoice', transforms=[
        [dict(type='RandomChoiceResize', scales=scales, keep_ratio=True)],
        [dict(type='RandomChoiceResize', scales=[(400, 4200), (500, 4200), (600, 4200)], keep_ratio=True),
         dict(type='RandomCrop', crop_type='absolute_range', crop_size=(512, 640), allow_negative_crop=True),
         dict(type='RandomChoiceResize', scales=scales, keep_ratio=True)]]),
    dict(type='PackDetInputs')]))
