"""TimesFM 2.5 quantile-forecasting adapter.

A self-contained wrapper around the ``timesfm_2p5_torch`` model that exposes a
single method::

    predict_quantiles(context[n, C], horizon) -> (quantiles[n, Q, H], point[n, H])

The TimesFM 2.5 ``forecast`` returns ``full_preds[b, H, 1 + 9]`` where column 0
is the point/mean forecast and columns 1..9 are the deciles (0.1 .. 0.9). We
slice those into a clean ``[n, Q, H]`` quantile array plus a ``[n, H]`` point
array.

Adapted from
``uni2ts/experiments/mech_interp/block2_stress/models/timesfm25.py``; heavy
imports are deferred to construction time so the rest of the package imports
without torch/timesfm present.
"""
from __future__ import annotations

import numpy as np

# TimesFM 2.5 emits 9 deciles. The pipeline standardises on these levels.
DEFAULT_QUANTILE_LEVELS: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def _batched(items, n):
    for i in range(0, len(items), n):
        yield items[i : i + n]


class TimesFM25:
    def __init__(
        self,
        quantile_levels=DEFAULT_QUANTILE_LEVELS,
        context_length: int = 2048,
        device: str = "cuda:0",
        checkpoint: str | None = None,
    ):
        self.quantile_levels = tuple(quantile_levels)
        self.context_length = context_length
        self.device = device
        self._compiled_key = None

        import os

        from huggingface_hub import hf_hub_download
        from timesfm.timesfm_2p5 import timesfm_2p5_torch

        cls = timesfm_2p5_torch.TimesFM_2p5_200M_torch
        repo = checkpoint or cls.DEFAULT_REPO_ID
        self.tfm = cls()
        if os.path.isdir(repo):
            weights = os.path.join(repo, cls.WEIGHTS_FILENAME)
        else:
            weights = hf_hub_download(repo_id=repo, filename=cls.WEIGHTS_FILENAME)
        # load_checkpoint loads weights and moves the module to its device.
        self.tfm.model.load_checkpoint(weights, torch_compile=self.tfm.torch_compile)
        self._move_to_device(device)

    def _move_to_device(self, device: str) -> None:
        if device in (None, "auto"):
            return
        import torch

        dev = torch.device(device)
        self.tfm.model.to(dev)
        self.tfm.model.device = dev

    @property
    def num_quantiles(self) -> int:
        return len(self.quantile_levels)

    def _ensure_compiled(self, ctx_len: int, horizon: int, batch_size: int) -> None:
        """(Re)compile sized to the workload so VRAM stays bounded. Context and
        horizon are rounded up to a multiple of the model patch length."""
        from timesfm import configs

        p = self.tfm.model.p
        round_up = lambda x: max(p, ((x + p - 1) // p) * p)
        max_context = round_up(min(self.context_length, ctx_len))
        max_horizon = round_up(horizon)
        pcbs = min(batch_size, 64)
        key = (max_context, max_horizon, pcbs)
        if self._compiled_key == key:
            return
        self.tfm.compile(
            forecast_config=configs.ForecastConfig(
                max_context=max_context,
                max_horizon=max_horizon,
                infer_is_positive=True,
                use_continuous_quantile_head=True,
                fix_quantile_crossing=True,
                force_flip_invariance=True,
                return_backcast=False,
                normalize_inputs=True,
                per_core_batch_size=pcbs,
            )
        )
        self._compiled_key = key

    def predict_quantiles(
        self,
        context: list[np.ndarray] | np.ndarray,
        horizon: int,
        batch_size: int = 64,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Forecast quantiles for a batch of (possibly ragged) context windows.

        Returns ``(quantiles[n, Q, H], point[n, H])`` as float32.
        """
        contexts = [np.asarray(c, dtype=np.float32) for c in context]

        n = len(contexts)
        n_q = self.num_quantiles
        quantiles = np.empty((n, n_q, horizon), dtype=np.float32)
        points = np.empty((n, horizon), dtype=np.float32)

        # TimesFM left-pads every input to the compiled `max_context` with zeros;
        # when an input is much shorter than max_context the large masked region
        # makes the model emit NaNs. So we bucket inputs by exact length and
        # compile `max_context` to each bucket's length -- inputs then fill the
        # context with at most a sub-patch pad, and results match running each
        # series alone. Uniform-length groups (the common case) form one bucket;
        # gift-eval datasets have very few distinct lengths so recompiles are few.
        by_len: dict[int, list[int]] = {}
        for i, c in enumerate(contexts):
            by_len.setdefault(c.shape[0], []).append(i)

        for length, idxs in sorted(by_len.items()):
            self._ensure_compiled(length, horizon, batch_size)
            for chunk in _batched(idxs, batch_size):
                inputs = [np.nan_to_num(contexts[i], nan=0.0).astype(np.float32) for i in chunk]
                point, full = self.tfm.forecast(horizon=horizon, inputs=inputs)
                full = np.asarray(full, dtype=np.float32)    # [b, H, 1 + Q]
                point = np.asarray(point, dtype=np.float32)  # [b, H]
                q = full[:, :horizon, 1 : 1 + n_q].transpose(0, 2, 1)  # [b, Q, H]
                for j, i in enumerate(chunk):
                    quantiles[i] = q[j]
                    points[i] = point[j, :horizon]
        return quantiles, points
