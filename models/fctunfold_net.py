"""FCTUnfold-Net: deep unfolded fully-connected tensor network.

The model follows the notation of the paper:

* LBM  : low-rank background module (TMO + FCLF)
* FCLF : fully-connected low-rank fusion with five LR-SVT branches
* STM  : sparse target module (STO + target proximal + target refinement)
* NEM  : noise estimation module
* SDRM : sequence data reconstruction module
* DEPH : dual-evidence pixel head

The input is a sequence ``(B, 1, T, H, W)`` in [0, 1].  The model returns
``(target_logits, reconstructed_sequence)`` with shape ``(B, 1, T, H, W)``.
"""

import math

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# 4D patch tensor construction
# ---------------------------------------------------------------------------
def patchify(x, nw):
    """(B, 1, T, H, W) -> (B, nw, nw, T, Np) using non-overlapping patches."""
    B, C, T, H, W = x.shape
    if C != 1:
        raise ValueError("FCTUnfold-Net expects single-channel grayscale input")
    if H % nw != 0 or W % nw != 0:
        raise ValueError(f"H and W must be divisible by nw={nw}, got {H}x{W}")
    nh, nw2 = H // nw, W // nw
    y = x.view(B, C, T, nh, nw, nw2, nw).squeeze(1)
    y = y.permute(0, 3, 5, 1, 2, 4).contiguous()
    return y.view(B, nw, nw, T, nh * nw2)


def unpatchify(y, H, W):
    """(B, nw, nw, T, Np) -> (B, 1, T, H, W)."""
    B, nw1, nw2, T, _ = y.shape
    nh, nw3 = H // nw1, W // nw2
    y = y.view(B, nw1, nw2, T, nh, nw3)
    y = y.permute(0, 3, 4, 1, 5, 2).contiguous()
    return y.view(B, 1, T, H, W)


# ---------------------------------------------------------------------------
# Tensor unfoldings used by FCLF
# ---------------------------------------------------------------------------
UNFOLDINGS = {
    "tt1":   ((1, 2, 3, 4), 1),
    "tt12":  ((1, 2, 3, 4), 2),
    "tt123": ((1, 2, 3, 4), 3),
    "tr13":  ((1, 3, 2, 4), 2),
    "tr23":  ((2, 3, 4, 1), 2),
}
DEFAULT_UNFOLDINGS = ("tt1", "tt12", "tt123", "tr13", "tr23")


def unfold(b, name):
    perm, split = UNFOLDINGS[name]
    p = b.permute(0, *perm).contiguous()
    s = p.shape
    rows = 1
    for i in range(split):
        rows *= s[1 + i]
    cols = 1
    for i in range(split, 4):
        cols *= s[1 + i]
    return p.view(s[0], rows, cols)


def refold(m, name, shape):
    """Inverse of :func:`unfold` for the same unfolding."""
    perm, _ = UNFOLDINGS[name]
    p = m.view(shape[0], *[shape[i] for i in perm])
    inv = [0] * 4
    for i, d in enumerate(perm):
        inv[d - 1] = i + 1
    return p.permute(0, *inv).contiguous()


# ---------------------------------------------------------------------------
# LR-SVT and FCLF
# ---------------------------------------------------------------------------
class LRSVT(nn.Module):
    """Learnable residual singular-value thresholding (LR-SVT).

    ``out = M + beta * (prox(M) - M)`` where ``beta`` is learnable and
    ``prox`` is singular-value thresholding with a fixed ratio of the
    spectral norm.  With ``beta=1`` this is standard SVT; the residual form
    lets gradients pass through the input branch as well.
    """

    def __init__(self, tau_ratio=0.05):
        super().__init__()
        self.tau_ratio = tau_ratio
        self.beta = nn.Parameter(torch.ones(1))

    def forward(self, m):
        m = torch.nan_to_num(m, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
        with torch.no_grad():
            try:
                u, s, vh = torch.linalg.svd(m, full_matrices=False)
            except RuntimeError:
                return m
            tau = self.tau_ratio * s[..., :1]
            s2 = torch.clamp(s - tau, min=0.0)
            prox = (u * s2.unsqueeze(-2)) @ vh
            removed = prox - m
        return m + self.beta * removed


class FCLF(nn.Module):
    """Fully-connected low-rank fusion over five tensor unfoldings."""

    def __init__(self, unfoldings=DEFAULT_UNFOLDINGS, tau_ratio=0.05):
        super().__init__()
        self.unfoldings = tuple(unfoldings)
        for name in self.unfoldings:
            if name not in UNFOLDINGS:
                raise ValueError(f"Unknown unfolding: {name}")
        self.svt = nn.ModuleDict({name: LRSVT(tau_ratio) for name in self.unfoldings})
        self.w_raw = nn.Parameter(torch.zeros(len(self.unfoldings)))

    def forward(self, z):
        weights = torch.softmax(self.w_raw, 0)
        out = 0
        for i, name in enumerate(self.unfoldings):
            out = out + weights[i] * refold(
                self.svt[name](unfold(z, name)), name, z.shape
            )
        return out


class LBM(nn.Module):
    """Low-rank background module: temporal mean operation + FCLF."""

    def __init__(self, unfoldings=DEFAULT_UNFOLDINGS, tau_ratio=0.05,
                 bg_mode="mean_plus_unfold", b_gain_init=0.1):
        super().__init__()
        if bg_mode not in ("mean_plus_unfold", "mean_only", "unfold_only"):
            raise ValueError(f"Unknown bg_mode: {bg_mode}")
        self.bg_mode = bg_mode
        self.use_lowrank = bg_mode != "mean_only"
        if self.use_lowrank:
            self.fclf = FCLF(unfoldings, tau_ratio)
            self.b_gain = nn.Parameter(torch.tensor(float(b_gain_init)))

    def forward(self, y):
        if self.bg_mode == "mean_only":
            return y.mean(3, keepdim=True).expand_as(y)
        if self.bg_mode == "unfold_only":
            return self.fclf(y)
        coarse = y.mean(3, keepdim=True)
        return coarse + self.b_gain * self.fclf(y - coarse)


# ---------------------------------------------------------------------------
# Target pathway and refinement
# ---------------------------------------------------------------------------
class TargetProximalNet(nn.Module):
    """Lightweight network P_T used as a bounded residual in the STM.

    The primary sparse estimate is the fixed soft-threshold operation (STO);
    this network only learns a residual correction.
    """

    def __init__(self, width=4, scale_init=0.1, background_context=True):
        super().__init__()
        self.background_context = bool(background_context)
        in_channels = 2 if self.background_context else 1
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, width, 3, padding=1, bias=False),
            nn.GroupNorm(1, width), nn.ReLU(inplace=True),
            nn.Conv3d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(1, width), nn.ReLU(inplace=True),
            nn.Conv3d(width, 1, 3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.scale = nn.Parameter(torch.tensor(float(scale_init)))

    def forward(self, x, background=None):
        if self.background_context:
            if background is None:
                raise ValueError("background context is enabled but not provided")
            inp = torch.cat([x, background], dim=1)
        else:
            inp = x
        return self.scale * self.net(inp)


class TargetRefinementNet(nn.Module):
    """Lightweight network P_R refining the target estimate in image space."""

    def __init__(self, width=16, scale_init=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(1, width, 3, padding=1, bias=False),
            nn.GroupNorm(1, width), nn.ReLU(inplace=True),
            nn.Conv3d(width, 1, 3, padding=1),
        )
        self.scale = nn.Parameter(torch.tensor(float(scale_init)))

    def forward(self, timg):
        return timg + self.scale * self.net(timg)


class STM(nn.Module):
    """Sparse target module: STO + target proximal network P_T."""

    def __init__(self, lam_init=0.005, lam_min=0.001, lam_max=0.05,
                 sparse_width=4, background_context=True,
                 sparse_scale_init=0.1, use_sto=True):
        super().__init__()
        self.lam_min = float(lam_min)
        self.lam_max = float(lam_max)
        self.log_lam = nn.Parameter(torch.tensor(float(math.log(lam_init))))
        self.use_sto = bool(use_sto)
        self.sparse_prox = TargetProximalNet(
            width=sparse_width,
            scale_init=sparse_scale_init,
            background_context=background_context,
        )

    def lam(self):
        return self.log_lam.exp().clamp(self.lam_min, self.lam_max)

    def forward(self, D, B, N_prev, H, W):
        r = D - B - N_prev
        lam = self.lam()
        r_img = unpatchify(r, H, W)
        b_img = unpatchify(B, H, W)
        if self.use_sto:
            t_img = torch.sign(r_img) * (r_img.abs() - lam).clamp_min(0.0)
        else:
            t_img = torch.zeros_like(r_img)
        t_img = t_img + self.sparse_prox(r_img, b_img)
        return patchify(t_img, D.shape[1])


# ---------------------------------------------------------------------------
# Noise estimation and sequence data reconstruction
# ---------------------------------------------------------------------------
class NEM(nn.Module):
    """Noise estimation module: scalar shrinkage of the residual tensor."""

    def __init__(self, noise_mode="learnable"):
        super().__init__()
        if noise_mode not in ("learnable", "none"):
            raise ValueError(f"Unknown noise_mode: {noise_mode}")
        self.noise_mode = noise_mode
        self.n_raw = nn.Parameter(torch.zeros(1))

    def forward(self, D, B, T):
        if self.noise_mode == "none":
            return torch.zeros_like(D)
        return torch.sigmoid(self.n_raw) * (D - B - T)


class SDRM(nn.Module):
    """Sequence data reconstruction module (learned data-consistency update).

    Modes:
      * ``learned``: D_k = D_{k-1} + s * CNN([B_k+T_k+N_k, D_{k-1}])
      * ``plain``  : D_k = B_k + T_k + N_k

    ``feedback_input`` controls whether the previous tensor is used as an
    additional input to the network (``both``) or not (``recon``).
    """

    def __init__(self, width=4, scale_init=0.1, feedback_mode="learned",
                 feedback_input="both"):
        super().__init__()
        if feedback_mode not in ("learned", "plain"):
            raise ValueError(f"Unknown feedback_mode: {feedback_mode}")
        if feedback_input not in ("both", "recon"):
            raise ValueError(f"Unknown feedback_input: {feedback_input}")
        self.feedback_mode = feedback_mode
        self.feedback_input = feedback_input
        if feedback_mode == "learned":
            in_channels = 2 if feedback_input == "both" else 1
            self.net = nn.Sequential(
                nn.Conv3d(in_channels, width, 3, padding=1, bias=False),
                nn.GroupNorm(1, width), nn.ReLU(inplace=True),
                nn.Conv3d(width, width, 3, padding=1, bias=False),
                nn.GroupNorm(1, width), nn.ReLU(inplace=True),
                nn.Conv3d(width, 1, 3, padding=1),
            )
            nn.init.normal_(self.net[-1].weight, std=0.001)
            nn.init.zeros_(self.net[-1].bias)
            self.scale = nn.Parameter(torch.tensor(float(scale_init)))

    def forward(self, recon, d_prev):
        if self.feedback_mode == "plain":
            return recon
        inp = recon
        if self.feedback_input == "both":
            inp = torch.cat([recon, d_prev], dim=1)
        return d_prev + self.scale * self.net(inp)


# ---------------------------------------------------------------------------
# Dual-evidence pixel head
# ---------------------------------------------------------------------------
class DEPH(nn.Module):
    """Dual-evidence pixel head (two 3D-convolution blocks)."""

    def __init__(self, head_width=16, head_input="tb"):
        super().__init__()
        if head_input not in ("tb", "t"):
            raise ValueError(f"Unknown head_input: {head_input}")
        self.head_input = head_input
        in_channels = 2 if head_input == "tb" else 1
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, head_width, 3, padding=1, bias=False),
            nn.GroupNorm(1, head_width), nn.ReLU(inplace=True),
            nn.Conv3d(head_width, head_width, 3, padding=1, bias=False),
            nn.GroupNorm(1, head_width), nn.ReLU(inplace=True),
            nn.Conv3d(head_width, 1, 1),
        )
        nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.constant_(self.net[-1].bias, -2.0)

    def forward(self, t_img, b_img):
        inp = torch.cat([t_img, b_img], dim=1) if self.head_input == "tb" else t_img
        return self.net(inp)


# ---------------------------------------------------------------------------
# One unfolded stage and the full network
# ---------------------------------------------------------------------------
class FCTUnfoldStage(nn.Module):
    """One FCTUnfold-Net stage: LBM -> STM -> NEM, followed by SDRM.

    The SDRM is kept on each stage so that the full network can apply the
    target refinement branch P_R before the data-consistency update, as in
    the paper.  The actual SDRM call is made by :class:`FCTUnfoldNet`.
    """

    def __init__(self, unfoldings=DEFAULT_UNFOLDINGS, tau_ratio=0.05,
                 bg_mode="mean_plus_unfold", b_gain_init=0.1,
                 lam_init=0.005, lam_min=0.001, lam_max=0.05,
                 sparse_width=4, background_context=True,
                 use_sto=True, noise_mode="learnable",
                 feedback_mode="learned", feedback_input="both",
                 merge_width=4, sparse_scale_init=0.1,
                 merge_scale_init=0.1):
        super().__init__()
        self.lbm = LBM(
            unfoldings=unfoldings,
            tau_ratio=tau_ratio,
            bg_mode=bg_mode,
            b_gain_init=b_gain_init,
        )
        self.stm = STM(
            lam_init=lam_init,
            lam_min=lam_min,
            lam_max=lam_max,
            sparse_width=sparse_width,
            background_context=background_context,
            sparse_scale_init=sparse_scale_init,
            use_sto=use_sto,
        )
        self.nem = NEM(noise_mode=noise_mode)
        self.sdrm = SDRM(
            width=merge_width,
            scale_init=merge_scale_init,
            feedback_mode=feedback_mode,
            feedback_input=feedback_input,
        )

    def forward(self, D, T_prev, N_prev, H, W):
        y = D - T_prev - N_prev
        B = self.lbm(y)
        T = self.stm(D, B, N_prev, H, W)
        N = self.nem(D, B, T)
        return B, T, N


class FCTUnfoldNet(nn.Module):
    """Deep-unfolded fully-connected tensor network for moving IRSTD."""

    def __init__(self, T=8, nw=16, stages=5, unfoldings=DEFAULT_UNFOLDINGS,
                 tau_ratio=0.05, bg_mode="mean_plus_unfold", b_gain_init=0.1,
                 lam_init=0.005, refine_width=16, refine_scale_init=0.1,
                 head_width=16, head_input="tb",
                 sparse_width=4, merge_width=4,
                 background_context=True, use_sto=True,
                 feedback_mode="learned", feedback_input="both",
                 noise_mode="learnable",
                 sparse_scale_init=0.1, merge_scale_init=0.1,
                 lam_min=0.001, lam_max=0.05):
        super().__init__()
        if stages < 1:
            raise ValueError("stages must be >= 1")
        self.T = T
        self.nw = nw
        self.stages = nn.ModuleList(
            [
                FCTUnfoldStage(
                    unfoldings=unfoldings,
                    tau_ratio=tau_ratio,
                    bg_mode=bg_mode,
                    b_gain_init=b_gain_init,
                    lam_init=lam_init,
                    lam_min=lam_min,
                    lam_max=lam_max,
                    sparse_width=sparse_width,
                    background_context=background_context,
                    use_sto=use_sto,
                    noise_mode=noise_mode,
                    feedback_mode=feedback_mode,
                    feedback_input=feedback_input,
                    merge_width=merge_width,
                    sparse_scale_init=sparse_scale_init,
                    merge_scale_init=merge_scale_init,
                )
                for _ in range(stages)
            ]
        )
        self.refinement = (
            TargetRefinementNet(width=refine_width, scale_init=refine_scale_init)
            if refine_width > 0 else None
        )
        self.deph = DEPH(head_width=head_width, head_input=head_input)

    def forward(self, x):
        """(B, 1, T, H, W) -> target logits and reconstructed sequence."""
        _, _, _, H, W = x.shape
        D0 = patchify(x, self.nw)
        D_prev = D0
        Tk = torch.zeros_like(D0)
        Nk = torch.zeros_like(D0)
        Bk = None
        for stage in self.stages:
            D_in = D_prev
            Bk, T_pre, Nk_next = stage(D_in, Tk, Nk, H, W)
            if self.refinement is not None:
                timg = unpatchify(T_pre, H, W)
                Tk = patchify(self.refinement(timg), self.nw)
            else:
                Tk = T_pre
            Nk = Nk_next
            recon = Bk + Tk + Nk
            D_prev = patchify(
                stage.sdrm(unpatchify(recon, H, W), unpatchify(D_in, H, W)),
                self.nw,
            )
        t_img = unpatchify(Tk, H, W)
        b_img = unpatchify(Bk, H, W)
        t_k = self.deph(t_img, b_img)
        d_k = unpatchify(D_prev, H, W)
        return t_k, d_k
