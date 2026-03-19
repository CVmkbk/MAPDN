import os
from types import SimpleNamespace

import numpy as np
import torch as th

from critics.masked_maac_critic import MaskedAttentionCritic
from utilities.graph_utils import build_prior_bias_matrix


TMP_DIR = "/tmp/masked_maac_smoke"


def write_graph_files():
    os.makedirs(TMP_DIR, exist_ok=True)
    mask = np.array(
        [
            [0, 1, 0],
            [1, 0, 1],
            [0, 1, 0],
        ],
        dtype=np.float32,
    )
    prior = np.array(
        [
            [0.0, 0.9, 0.0],
            [0.2, 0.0, 1.0],
            [0.0, 0.7, 0.0],
        ],
        dtype=np.float32,
    )
    np.save(os.path.join(TMP_DIR, "adj_mask.npy"), mask)
    np.save(os.path.join(TMP_DIR, "edge_prior.npy"), prior)
    return mask, prior


def build_args(
    attention_mode="mask_prior",
    prior_bias_mode="log",
    beta_mode="fixed",
    beta_init=0.5,
    attend_heads=1,
):
    write_graph_files()
    return SimpleNamespace(
        hid_size=16,
        attend_heads=attend_heads,
        obs_size=5,
        action_dim=1,
        agent_num=3,
        continuous=True,
        norm_in=False,
        graph_mask_path=os.path.join(TMP_DIR, "adj_mask.npy"),
        edge_prior_path=os.path.join(TMP_DIR, "edge_prior.npy"),
        graph_dir=None,
        attention_mode=attention_mode,
        prior_bias_mode=prior_bias_mode,
        prior_bias_eps=1e-6,
        beta_mode=beta_mode,
        beta_init=beta_init,
        beta_transform="softplus",
        edge_prior_scale=beta_init,
        mask_fill_value=-1e9,
        full_attention_fallback=False,
        symmetrize_mask=False,
        symmetrize_prior=False,
    )



def test_forward_smoke():
    args = build_args()
    critic = MaskedAttentionCritic(args)
    batch_size = 4
    states = [th.randn(batch_size, args.obs_size) for _ in range(args.agent_num)]
    actions = [th.randn(batch_size, args.action_dim) for _ in range(args.agent_num)]
    sa = [th.cat((s, a), dim=-1) for s, a in zip(states, actions)]

    out = critic((states, actions, sa))
    assert len(out) == args.agent_num
    for agent_rets in out:
        q, reg = agent_rets
        assert q.shape == (batch_size, 1)
        assert reg.shape == (1, 1)



def test_modes_apply_expected_structure():
    base_logits = th.tensor([[[0.2, 0.2]]], dtype=th.float32)

    critic_full = MaskedAttentionCritic(build_args(attention_mode="full", beta_init=0.0))
    out_full = critic_full._apply_attention_structure(base_logits.clone(), agent_index=1, head_index=0)
    assert th.allclose(out_full, base_logits)

    critic_mask = MaskedAttentionCritic(build_args(attention_mode="mask", beta_init=0.0))
    out_mask = critic_mask._apply_attention_structure(base_logits.clone(), agent_index=0, head_index=0)
    assert out_mask[0, 0, 1] < -1e8
    assert th.isclose(out_mask[0, 0, 0], base_logits[0, 0, 0])

    critic_prior = MaskedAttentionCritic(
        build_args(attention_mode="mask_prior", prior_bias_mode="log", beta_init=0.5)
    )
    out_prior = critic_prior._apply_attention_structure(base_logits.clone(), agent_index=1, head_index=0)
    assert out_prior[0, 0, 1] > out_prior[0, 0, 0]



def test_beta_parameterization_modes():
    scalar_args = build_args(beta_mode="learnable_scalar", beta_init=0.5)
    scalar_critic = MaskedAttentionCritic(scalar_args)
    scalar_beta = scalar_critic.get_beta_values()
    assert scalar_beta.shape == (1,)
    assert scalar_critic.beta_param.requires_grad
    assert scalar_beta.item() > 0

    head_args = build_args(beta_mode="learnable_head", beta_init=0.7, attend_heads=2)
    head_critic = MaskedAttentionCritic(head_args)
    head_beta = head_critic.get_beta_values()
    assert head_beta.shape == (2,)
    assert head_critic.beta_param.requires_grad
    assert th.all(head_beta > 0)



def test_zscore_bias_builder():
    mask, prior = write_graph_files()
    bias = build_prior_bias_matrix(prior=prior, mask=mask, mode="zscore", eps=1e-6)
    valid_row = bias[1, mask[1] > 0]
    assert np.isclose(valid_row.mean(), 0.0, atol=1e-6)


if __name__ == "__main__":
    test_forward_smoke()
    test_modes_apply_expected_structure()
    test_beta_parameterization_modes()
    test_zscore_bias_builder()
    print("masked attention smoke tests passed")
