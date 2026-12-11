"""SynAdapt: Dead-ReLU Fix + Cold-Start Perturbation + Quad-Adaptation Architecture.

Surgical fixes over SynAdapt:
1. Smooth Non-Dying LLM Gate (`w_L = 0.25 * sigmoid(llm_gate)` with bias -1.5, `proj_l` small normal
   init std=0.02, light L2 0.005 instead of dead ReLU + zero-init + L1):
   - Eliminates the Epoch-1 dead-ReLU trap (where 24/26 splits had mean_w_L == 0.000).
   - Starts conservatively at w_L ~ 0.045, keeps gradient flow alive on every batch, and smoothly
     expands up to 0.25 where orthogonalized LLM semantics add genuine signal (or shrinks to ~0.01).
2. Double-Drug Cold-Start Simulation (`apply_cold_start_perturbation` in train.py):
   - Addresses the structural blindspot that `double_unseen == 0` on 100% of training rows by
     simulating unseen-drug feature perturbation + OOD context jitter during training.
"""
from typing import Dict, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F


class GEGLUMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, drop: float = 0.15):
        super().__init__()
        self.proj = nn.Linear(in_dim, 2 * out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.proj(x).chunk(2, dim=-1)
        return self.drop(self.norm(a * F.gelu(b)))


class BilinearCellularModulator(nn.Module):
    """Biological Adaptation: Factorized Bilinear Cell-Partner State Update + Symmetric FiLM."""

    def __init__(self, hidden: int, rank: int = 32, drop: float = 0.15):
        super().__init__()
        self.u_cell = nn.Linear(hidden, rank, bias=False)
        self.v_drug = nn.Linear(hidden, rank, bias=False)
        self.w_state = nn.Linear(rank, hidden)
        self.state_ln = nn.LayerNorm(hidden)
        self.film_gen = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2 * hidden),
        )
        self.out_ln = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(drop)

    def forward(self, target_drug: torch.Tensor, partner_drug: torch.Tensor, cell_h: torch.Tensor) -> torch.Tensor:
        bil = F.silu(self.u_cell(cell_h)) * F.silu(self.v_drug(partner_drug))
        env_state = self.state_ln(cell_h + self.drop(self.w_state(bil)))
        gamma, beta = self.film_gen(env_state).chunk(2, dim=-1)
        return self.out_ln(target_drug * (1.0 + torch.tanh(gamma)) + beta)


class SynAdaptMember(nn.Module):
    """Single member with 2-way Chem Gate + Smooth Non-Dying LLM Gate + Bilinear Modulator + AutoAuxHead."""

    def __init__(self, dims: Dict[str, int], use_llm: bool = True, hidden: int = 128, ctx_dim: int = 8):
        super().__init__()
        self.use_llm = use_llm
        self.hidden = hidden

        d_drop = 0.25 if dims["D"] > 1500 else 0.15
        g_drop = 0.25 if dims["G"] > 1500 else 0.15

        self.enc_d = nn.Sequential(
            nn.Dropout(d_drop),
            nn.Linear(dims["D"], hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.enc_m = nn.Sequential(
            nn.Dropout(0.10),
            nn.Linear(dims["M"], 2 * hidden),
            nn.LayerNorm(2 * hidden),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(2 * hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.enc_l = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(dims["L"], hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        # Small non-zero init (std=0.02) guarantees immediate gradient flow into llm_gate from step 1!
        self.proj_l = nn.Linear(hidden, hidden)
        nn.init.normal_(self.proj_l.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.proj_l.bias)

        self.enc_g = nn.Sequential(
            nn.Dropout(g_drop),
            nn.Linear(dims["G"], 2 * hidden),
            nn.LayerNorm(2 * hidden),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(2 * hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )

        # Modality Adaptation Part A: Clean 2-way Chemical View Simplex (w_D, w_M)
        self.chem_gate = nn.Sequential(
            nn.Linear(hidden + ctx_dim, 32),
            nn.GELU(),
            nn.Linear(32, 2),
        )
        nn.init.zeros_(self.chem_gate[-1].weight)
        self.chem_gate[-1].bias.data = torch.tensor([0.0, 0.35])

        # Modality Adaptation Part B: Smooth Bounded Non-Dying Gate w_L = 0.25 * sigmoid(gate_L)
        # Bias -1.5 -> initial w_L ~ 0.045 (never dead, never forces 10% noise floor)
        self.llm_gate = nn.Sequential(
            nn.Linear(hidden + ctx_dim, 24),
            nn.GELU(),
            nn.Linear(24, 1),
        )
        nn.init.zeros_(self.llm_gate[-1].weight)
        nn.init.constant_(self.llm_gate[-1].bias, -1.5)

        self.drug_ln = nn.LayerNorm(hidden)
        self.modulator = BilinearCellularModulator(hidden, rank=max(24, hidden // 4), drop=0.15)

        self.trunk = nn.Sequential(
            GEGLUMLP(6 * hidden, 2 * hidden, drop=0.20),
            GEGLUMLP(2 * hidden, hidden, drop=0.15),
        )
        self.cls_head = nn.Linear(hidden, 1)
        self.aux_reg_head = nn.Linear(hidden, 1)

    def _fuse_drug(
        self, d_raw: torch.Tensor, m_raw: torch.Tensor, l_raw: torch.Tensor, w_dm: torch.Tensor, w_l: torch.Tensor
    ) -> torch.Tensor:
        hd = self.enc_d(d_raw)
        hm = self.enc_m(m_raw)
        base_chem = w_dm[:, 0:1] * hd + w_dm[:, 1:2] * hm
        if self.use_llm:
            hl = self.proj_l(self.enc_l(l_raw))
            return self.drug_ln(base_chem + w_l.unsqueeze(-1) * hl)
        return self.drug_ln(base_chem)

    def forward(self, z: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cell = self.enc_g(z["G"])
        gate_in = torch.cat([cell, z["ctx"]], dim=-1)
        w_dm = F.softmax(self.chem_gate(gate_in), dim=-1)  # [B, 2] = (w_D, w_M)
        if self.use_llm:
            # Smooth non-dying bounded gate in (0, 0.25)
            w_l = 0.25 * torch.sigmoid(self.llm_gate(gate_in).squeeze(-1))
        else:
            w_l = torch.zeros_like(w_dm[:, 0])

        da = self._fuse_drug(z["Da"], z["Ma"], z["La"], w_dm, w_l)
        db = self._fuse_drug(z["Db"], z["Mb"], z["Lb"], w_dm, w_l)

        ua = self.modulator(da, db, cell)
        vb = self.modulator(db, da, cell)

        readout = torch.cat(
            [da + db, torch.abs(da - db), ua + vb, torch.abs(ua - vb), ua * vb, cell],
            dim=-1,
        )
        h = self.trunk(readout)
        cls_logit = self.cls_head(h).squeeze(-1)
        aux_reg = self.aux_reg_head(h).squeeze(-1)
        w_all = torch.cat([w_dm, w_l.unsqueeze(-1)], dim=-1)  # [B, 3] = (w_D, w_M, w_L)
        return cls_logit, aux_reg, w_all


class SynAdaptModel(nn.Module):
    """Complete Quad-Adaptation Ensemble with Automatic Cohort-Quality Priors & Epistemic Dual-Regime Adapter."""

    def __init__(
        self,
        dims: Dict[str, int],
        arm: str,
        hidden: int = 128,
        n_members: int = 3,
        ctx_dim: int = 8,
        regime_init_bias: float = 0.0,
    ):
        super().__init__()
        self.arm = arm
        use_llm = arm != "synadapt_no_llm"
        self.members = nn.ModuleList(
            [SynAdaptMember(dims, use_llm=use_llm, hidden=hidden, ctx_dim=ctx_dim) for _ in range(n_members)]
        )

        self.regime_adapter = nn.Sequential(
            nn.Linear(ctx_dim + 3, 24),
            nn.Tanh(),
            nn.Linear(24, 1),
        )
        nn.init.zeros_(self.regime_adapter[-1].weight)
        nn.init.constant_(self.regime_adapter[-1].bias, float(regime_init_bias))

        self.member_logits: Optional[torch.Tensor] = None
        self.member_aux_regs: Optional[torch.Tensor] = None
        self.last_mod_weights: Optional[torch.Tensor] = None
        self.last_regime_beta: Optional[torch.Tensor] = None

    def forward(self, z: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b_cal = z["_base_logit"]
        m_logits, m_auxs, m_weights = [], [], []
        for m in self.members:
            lg, aux, w = m(z)
            m_logits.append(lg)
            m_auxs.append(aux)
            m_weights.append(w)

        stacked_direct = torch.stack(m_logits, dim=1)
        self.member_aux_regs = torch.stack(m_auxs, dim=1)
        mean_w = torch.stack(m_weights, dim=1).mean(dim=1)
        self.last_mod_weights = mean_w

        if self.arm == "synadapt_direct":
            self.member_logits = stacked_direct
            beta = torch.ones_like(b_cal)
            self.last_regime_beta = beta
            return stacked_direct.mean(dim=1), mean_w, beta

        mean_direct = stacked_direct.mean(dim=1)
        epistemic_sd = stacked_direct.std(dim=1, unbiased=False).detach().clamp(0.0, 3.0) / 3.0
        disagree = torch.abs(mean_direct.detach() - b_cal).clamp(0.0, 5.0) / 5.0
        base_conf = torch.abs(b_cal).clamp(0.0, 5.0) / 5.0

        regime_in = torch.cat(
            [z["ctx"], epistemic_sd.unsqueeze(-1), disagree.unsqueeze(-1), base_conf.unsqueeze(-1)],
            dim=-1,
        )
        beta = torch.sigmoid(self.regime_adapter(regime_in).squeeze(-1))
        self.last_regime_beta = beta

        adapted_members = beta.unsqueeze(1) * stacked_direct + (1.0 - beta.unsqueeze(1)) * b_cal.unsqueeze(1)
        self.member_logits = adapted_members
        return adapted_members.mean(dim=1), mean_w, beta


def within_cell_rank_loss(z: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, cell_ids: torch.Tensor) -> torch.Tensor:
    if not mask.any():
        return z.sum() * 0.0
    zv = z[mask]
    yv = y[mask]
    cv = cell_ids[mask]
    pair = (cv[:, None] == cv[None, :]) & (yv[:, None] > 0.5) & (yv[None, :] < 0.5)
    if not pair.any():
        return z.sum() * 0.0
    diff = zv[None, :] - zv[:, None]
    return F.softplus(diff[pair]).mean()


def global_pair_rank_loss(z: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    pos = z[(y > 0.5) & mask][:128]
    neg = z[(y < 0.5) & mask][:256]
    if len(pos) == 0 or len(neg) == 0:
        return z.sum() * 0.0
    return F.softplus(neg[None, :] - pos[:, None]).mean()


def synadapt_objective(
    member_logits: torch.Tensor,
    member_aux_regs: torch.Tensor,
    mod_weights: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    aux_target: torch.Tensor,
    cell_ids: torch.Tensor,
    aux_weight: float = 0.20,
    cell_rank_w: float = 0.10,
    global_rank_w: float = 0.05,
    llm_l2_w: float = 0.005,
) -> torch.Tensor:
    """Classification BCE + Within-Cell/Global Ranking + Cohort-Adaptive Continuous Huber Aux + Light L2 on w_L."""
    k_members = member_logits.shape[1]
    if mask.any():
        bce = torch.stack(
            [F.binary_cross_entropy_with_logits(member_logits[mask, k], y[mask]) for k in range(k_members)]
        ).mean()
    else:
        bce = member_logits.sum() * 0.0

    aux_loss = torch.stack(
        [F.smooth_l1_loss(member_aux_regs[:, k], aux_target, beta=1.0) for k in range(k_members)]
    ).mean()

    c_rank = (
        torch.stack([within_cell_rank_loss(member_logits[:, k], y, mask, cell_ids) for k in range(k_members)]).mean()
        if cell_rank_w > 0
        else member_logits.sum() * 0.0
    )
    g_rank = (
        torch.stack([global_pair_rank_loss(member_logits[:, k], y, mask) for k in range(k_members)]).mean()
        if global_rank_w > 0
        else member_logits.sum() * 0.0
    )
    # Mild L2 (not aggressive L1) prevents dead-gate collapse while gently regularizing w_L
    reg_w_l = mod_weights[:, 2].square().mean()
    return bce + aux_weight * aux_loss + cell_rank_w * c_rank + global_rank_w * g_rank + llm_l2_w * reg_w_l
