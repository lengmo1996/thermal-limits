"""Quality-ranking loss on the KAIST baseline (module transfer).

The head of the LLVIP 'point' arm (replication/point.py: VFNetScoreRelationHead, relation_mode='point',
relation_weight=0.05, relation_gap=0.1), whose baseline is the same localization_infodrop recipe as
kaist_baseline. The head requires one class and the ATSS top-9 assigner, so it applies to KAIST and not to FLIR.
Only the bbox_head type and its three relation arguments differ from kaist_baseline.
"""
_base_ = './kaist_baseline.py'
custom_imports = dict(imports=_base_.custom_imports['imports'] +
                      ['projects.models.dense_heads.vfnet_score_relation_head'],
                      allow_failed_imports=False)
model = dict(bbox_head=dict(type='VFNetScoreRelationHead', relation_mode='point', relation_weight=0.05,
                            relation_gap=0.1))
