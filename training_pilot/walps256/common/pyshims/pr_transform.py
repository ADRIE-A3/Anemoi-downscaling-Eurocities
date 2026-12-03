"""
pr_transform.py -- square-root rain transform for the anemoi downscaler, as a subclass of the anemoi TopNormalizer
Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/common/pyshims/pr_transform.py
       (on PYTHONPATH in train_6b.sbatch / sample_6b.sbatch / eval_6b.sbatch via <run folder>/pyshims -> ../common/pyshims)
Used by: configs/dif_imf_dfv3_sqrtpr_x_parent.yaml, configs/dif_pmf_urbaug_sqrtpr.yaml (data.processors.normalizer._target_)
WHY  (user decision 2026-12-03, design of 2026-11-28): rain is very skewed (half of the pixel-hours dry, rare heavy rain). The diffusion
     model works with unit-variance fields, and a residual y - M.x of rain has no natural lower bound. With this class pr is predicted
     DIRECTLY (data.direct_prediction_fields: [pr], removed from data.residual_fields) in the transformed variable
         s = sqrt(max(pr, 0) / c)          (forward, before the normaliser; pr in kg m-2 s-1)
         pr = c * max(s, 0)^2               (inverse, after the de-normaliser)
     c (sqrt_scale) is set so that std(s) = 1 over the training years 2018-2021 of the target (scripts/35_pr_sqrt_scale.py), and the
     normaliser leaves pr alone (data.normalizer.none contains pr). Results: pr >= 0 by construction, dry = exactly 0, extremes compressed
     (50 mm/h is ~7x 1 mm/h instead of 50x).
HOW  Same key ('normalizer') and same call signature as anemoi.models.preprocessing.multi_dataset_normalizer.TopNormalizer, so the
     processor order of the config is unchanged and anemoi's own code paths are used: training builds the target with
     compute_residuals in physical units, then pre_processors (here: sqrt on pr, then the normaliser); inference post-processes
     (de-normaliser, then the square) and adds M.x only to residual fields. The transform is applied to every dataset that contains
     a variable of sqrt_variables: input_lres (the interpolated EUR-12 / coarse pr, so the model sees sqrt of the coarse rain too) and
     output (target / prediction); input_hres (forcings) has no pr.
     Tensors: last axis = variables. Handled cases (as FieldNormalizer): full variable axis of the dataset, or inverse with data_index.
     Any other shape raises (no silent skip).
v1 2026-12-03 (unit test: scripts/36_test_pr_transform.py)
"""
import torch
from anemoi.models.preprocessing.multi_dataset_normalizer import TopNormalizer


class TopNormalizerSqrtPr(TopNormalizer):
    def __init__(self, config=None, data_indices=None, statistics=None, sqrt_variables=("pr",), sqrt_scale=None):
        super().__init__(config=config, data_indices=data_indices, statistics=statistics)
        assert sqrt_scale is not None and float(sqrt_scale) > 0, "sqrt_scale (c) must be set"
        self.sqrt_scale = float(sqrt_scale)
        self.sqrt_variables = list(sqrt_variables)
        for v in self.sqrt_variables:
            m = config.get("none") or []
            assert v in m, f"{v} must be in data.normalizer.none (the normaliser must not rescale s)"
        dsi = {"input_lres": data_indices.data.input[0], "input_hres": data_indices.data.input[1], "output": data_indices.data.output}
        self._sqrt_pos = {}      # dataset -> (positions on the full variable axis, full data indices of those variables, n_full)
        for name, ix in dsi.items():
            n2i = ix.name_to_index
            full = [int(i) for i in ix.full]
            fidx = [int(n2i[v]) for v in self.sqrt_variables if v in n2i]
            self._sqrt_pos[name] = ([full.index(i) for i in fidx], fidx, len(full))

    def _positions(self, x, dataset, data_index=None):
        pos, fidx, nfull = self._sqrt_pos[dataset]
        if not fidx:
            return []
        if data_index is not None:
            di = [int(i) for i in data_index]
            return [di.index(i) for i in fidx if i in di]
        if x.shape[-1] == nfull:
            return pos
        raise ValueError(f"TopNormalizerSqrtPr: tensor with {x.shape[-1]} variables for dataset {dataset} (expected {nfull})")

    def transform(self, data, dataset, in_place=True):
        if not in_place:
            data = data.clone()
        for p in self._positions(data, dataset):
            data[..., p] = torch.sqrt(torch.clamp(data[..., p], min=0.0) / self.sqrt_scale)
        return super().transform(data, dataset, in_place=True)

    def inverse_transform(self, data, dataset, in_place=True, data_index=None):
        data = super().inverse_transform(data, dataset, in_place=in_place, data_index=data_index)
        for p in self._positions(data, dataset, data_index):
            data[..., p] = self.sqrt_scale * torch.clamp(data[..., p], min=0.0) ** 2
        return data
