"""Packed KDA reference backend. All accumulators and state tensors use FP32."""

import torch

FLA_CHUNK_SIZE = 64


def cdiv(n, d):
    return (n + d - 1) // d


def chunk_kda_varlen_prefill_recurrence(
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    chunk_size: int = FLA_CHUNK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return token residuals, incoming state per nonempty chunk and final state per row."""
    squeeze_batch = k.ndim == 3
    if squeeze_batch:
        k = k.unsqueeze(0)
        v = v.unsqueeze(0)
        g = g.unsqueeze(0)
        beta = beta.unsqueeze(0)
    if k.shape[0] != 1:
        raise ValueError(f"Expected packed batch_size=1 when using cu_seqlens, got {k.shape[0]}")

    _, T_total, H, K = k.shape
    V = v.shape[-1]
    num_seqs = int(cu_seqlens.numel()) - 1
    if initial_state is None:
        h_init_all = torch.zeros((num_seqs, H, V, K), dtype=torch.float32, device=k.device)
    else:
        h_init_all = initial_state.to(torch.float32).clone()

    v_new = torch.zeros_like(v, dtype=torch.float32)
    final_state = torch.zeros((num_seqs, H, V, K), dtype=torch.float32, device=k.device)
    chunk_states: list[torch.Tensor] = []

    for seq_idx in range(num_seqs):
        bos = int(cu_seqlens[seq_idx].item())
        eos = int(cu_seqlens[seq_idx + 1].item())
        seq_len = eos - bos
        h_state = h_init_all[seq_idx].clone()
        if seq_len <= 0:
            final_state[seq_idx] = h_state
            continue

        num_chunks = cdiv(seq_len, chunk_size)
        for chunk_idx in range(num_chunks):
            c_start = bos + chunk_idx * chunk_size
            c_end = min(c_start + chunk_size, T_total)

            k_c = k[0, c_start:c_end].to(torch.float32)
            v_c = v[0, c_start:c_end].to(torch.float32)
            g_c = g[0, c_start:c_end].to(torch.float32)
            beta_c = beta[0, c_start:c_end].to(torch.float32)

            g_cum = torch.cumsum(g_c, dim=0)
            g_last = g_cum[-1]
            h_running = h_state.clone()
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
            v_new[0, c_start:c_end] = v_delta_c
            decay_to_end = torch.exp(g_last.unsqueeze(0) - g_cum)
            k_decayed = k_c * decay_to_end
            h_state = h_state * torch.exp(g_last).unsqueeze(1) + torch.einsum(
                "thv,thk->hvk", v_delta_c, k_decayed
            )

            chunk_states.append(h_state.clone())

        final_state[seq_idx] = h_state

    chunk_states_tensor = (
        torch.stack(chunk_states, dim=0)
        if chunk_states
        else torch.zeros((0, H, V, K), dtype=torch.float32, device=k.device)
    )
    v_new_out = v_new.to(v.dtype)
    if squeeze_batch:
        v_new_out = v_new_out.squeeze(0)
    return v_new_out, chunk_states_tensor, final_state
