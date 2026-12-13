"""Packed KDA reference backend. All accumulators and state tensors use FP32."""

import torch

FLA_CHUNK_SIZE = 64


def cdiv(n, d):
    return (n + d - 1) // d


def chunk_kda_varlen_mixed_continuation(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    scale: float | None = None,
    chunk_size: int = FLA_CHUNK_SIZE,
    continuation_slot_map: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return scaled attention outputs and a persistent physical state bank.

    continuation_slot_map identifies each segment's physical slot. Segments
    execute in input order. Multiple segments can share a slot. With no map,
    each segment has a private slot. Only the supplied bank defines its size
    when initial_state is present.
    """
    squeeze_batch = q.ndim == 3
    if squeeze_batch:
        q = q.unsqueeze(0)
        k = k.unsqueeze(0)
        v = v.unsqueeze(0)
        g = g.unsqueeze(0)
        beta = beta.unsqueeze(0)
    if q.shape[0] != 1:
        raise ValueError(f"Expected packed batch_size=1 when using cu_seqlens, got {q.shape[0]}")

    _, T_total, H, K = q.shape
    V = v.shape[-1]
    if scale is None:
        scale = K ** -0.5

    num_seqs = int(cu_seqlens.numel()) - 1
    if initial_state is None:
        h_init_all = torch.zeros((num_seqs, H, V, K), dtype=torch.float32, device=q.device)
    else:
        h_init_all = initial_state.to(torch.float32).clone()

    o = torch.zeros((1, T_total, H, V), dtype=torch.float32, device=q.device)
    final_state = h_init_all.clone()

    for seq_idx in range(num_seqs):
        bos = int(cu_seqlens[seq_idx].item())
        eos = int(cu_seqlens[seq_idx + 1].item())
        seq_len = eos - bos
        if seq_len <= 0:
            continue
        slot = seq_idx if continuation_slot_map is None else int(continuation_slot_map[seq_idx])
        h_state = h_init_all[slot].clone()

        num_chunks = cdiv(seq_len, chunk_size)
        for chunk_idx in range(num_chunks):
            c_start = bos + chunk_idx * chunk_size
            c_end = min(c_start + chunk_size, eos)
            h_chunk_init = h_state.clone()

            q_c = q[0, c_start:c_end].to(torch.float32)
            k_c = k[0, c_start:c_end].to(torch.float32)
            v_c = v[0, c_start:c_end].to(torch.float32)
            g_c = g[0, c_start:c_end].to(torch.float32)
            beta_c = beta[0, c_start:c_end].to(torch.float32)

            g_cum = torch.cumsum(g_c, dim=0)
            h_running = h_chunk_init.clone()
            v_delta_list: list[torch.Tensor] = []
            for t_idx in range(c_end - c_start):
                k_t = k_c[t_idx]
                v_t = v_c[t_idx]
                g_t = g_c[t_idx]
                b_t = beta_c[t_idx].unsqueeze(-1)
                h_running = h_running * torch.exp(g_t).unsqueeze(1)
                v_pred = torch.einsum("hvk,hk->hv", h_running, k_t)
                v_delta = (v_t - v_pred) * b_t
                v_delta_list.append(v_delta)
                h_running = h_running + torch.einsum("hv,hk->hvk", v_delta, k_t)

            v_delta_c = torch.stack(v_delta_list, dim=0)
            q_decayed = q_c * torch.exp(g_cum - g_cum[:1]) * scale
            o_inter = torch.einsum("thk,hvk->thv", q_decayed, h_chunk_init)

            t_len = c_end - c_start
            g_diff = g_cum.unsqueeze(1) - g_cum.unsqueeze(0)
            causal_mask = torch.tril(torch.ones((t_len, t_len), dtype=torch.bool, device=q.device))
            g_diff_masked = torch.where(causal_mask.unsqueeze(-1).unsqueeze(-1), g_diff, float("-inf"))
            attn_qk = torch.einsum("thk,shk,tshk->tsh", q_c, k_c, torch.exp(g_diff_masked)) * scale
            o_intra = torch.einsum("tsh,shv->thv", attn_qk, v_delta_c)

            o[0, c_start:c_end] = o_inter + o_intra
            h_state = h_running

        final_state[slot] = h_state

    o_out = o.to(v.dtype)
    if squeeze_batch:
        o_out = o_out.squeeze(0)
    return o_out, final_state
