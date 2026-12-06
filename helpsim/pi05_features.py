"""pi0.5's internal features for the probe (report §5.1), served next to its actions.

``FeaturePolicy`` wraps an openpi ``Policy`` on the policy server (``scripts/openpi_run.py serve --features``). An
observation that carries ``"__features__": 1`` gets, besides the actions, ``features``: the vision-language backbone's
final-layer outputs over the prefix (camera images and prompt), averaged over the valid tokens (2048 numbers for
PaliGemma 2B). This is the same forward pass that fills the action expert's KV cache before sampling, run once more on
its own. Observations without the key are served exactly as before.

The client side is ``helpsim.pi05_shelf.ShelfRollout.spread``: its first sampled chunk asks for the features, and
``run_tree`` stores them in each node's frame archive as ``<path or root>/features``.
"""

from __future__ import annotations

import types

import numpy as np

FLAG = "__features__"


class FeaturePolicy:
    def __init__(self, policy):
        import jax.numpy as jnp
        from openpi.models import model as _model
        from openpi.models.pi0 import make_attn_mask
        from openpi.shared import nnx_utils

        self.policy = policy
        self._Observation = _model.Observation

        def prefix_features(model, observation):
            obs = _model.preprocess_observation(None, observation, train=False)
            tokens, mask, ar_mask = model.embed_prefix(obs)[:3]
            attn = make_attn_mask(mask, ar_mask)
            positions = jnp.cumsum(mask, axis=1) - 1
            (prefix_out, _), _ = model.PaliGemma.llm([tokens, None], mask=attn, positions=positions)
            w = mask[..., None].astype(prefix_out.dtype)
            return (prefix_out * w).sum(1) / jnp.maximum(w.sum(1), 1)

        self._features = nnx_utils.module_jit(types.MethodType(prefix_features, policy._model))

    @property
    def metadata(self):
        return self.policy.metadata

    def infer(self, obs: dict, **kwargs) -> dict:
        want = obs.get(FLAG)
        obs = {k: v for k, v in obs.items() if k != FLAG}
        out = self.policy.infer(obs, **kwargs)
        if want:
            import jax
            import jax.numpy as jnp

            inputs = self.policy._input_transform(jax.tree.map(lambda x: x, obs))
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            out["features"] = np.asarray(self._features(self._Observation.from_dict(inputs))[0], np.float32)
        return out
