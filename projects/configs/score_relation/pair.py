_base_ = '../localization_infodrop/baseline.py'
custom_imports = dict(imports=['projects.models.detectors.vfnet_localization_drop',
                               'projects.models.dense_heads.vfnet_score_relation_head'],
                      allow_failed_imports=False)
model = dict(bbox_head=dict(type='VFNetScoreRelationHead', relation_mode='pair',
                           relation_weight=.05, relation_gap=.1))
