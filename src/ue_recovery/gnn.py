"""Graph neural network surrogate of the user-equilibrium travel time of a partially repaired network.

Pure PyTorch (no torch_geometric needed). All states of one network share the same directed graph, so a batch is a
dense tensor [B, L, H] of link embeddings and [B, N, H] of node embeddings; message aggregation uses index_add_.

Architecture (edge-centric message passing with a global virtual node):
  e_a <- LN(e_a + phi_m([h_src(a), h_dst(a), e_a]))                     link update
  h_v <- LN(h_v + phi_u([h_v, mean_in m, mean_out m, g]))              node update (both directions)
  g   <- LN(g   + phi_g([g, mean_v h_v, mean_a e_a]))                   global update (long-range information)
Read-out: r = [mean_a psi(e_a), mean_v h_v, g] (3H) -> head MLP -> z;  per-link head -> UE volume/capacity
(auxiliary target). Target z = asinh(y / s_y), y = (TSTT_served(S) - TSTT_0) / TSTT_0.

Deep ensemble: M independently initialised members (different seeds and batch orders); their spread is the
uncertainty signal of evolution control.

Online adaptation inside a search run ("last-layer fine-tuning"): the message-passing body of every member is
frozen and the read-out embedding r of each state is computed once and cached. By default (ft_method="ridge") the
final linear layer of each member's head is refitted in closed form on the run's exact archive plus replayed
pre-training embeddings, as a ridge regression shrunk towards the member's pre-trained weights:
    w = argmin ||Phi w - z||^2 + lam ||w - w0||^2,  Phi = penultimate head features (+ bias column),
    lam = ft_ridge * mean(diag(Phi^T Phi)).
This is deterministic, takes milliseconds, keeps the members distinct (different Phi and w0) and leaves the
pre-trained body identical for every run. ft_method="adam" trains the whole head by mini-batch Adam instead.
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn


def get_device(prefer: str = "auto") -> torch.device:
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _mlp(i, h, o, layers=2):
    mods = []
    d = i
    for _ in range(layers - 1):
        mods += [nn.Linear(d, h), nn.SiLU()]
        d = h
    mods.append(nn.Linear(d, o))
    return nn.Sequential(*mods)


@dataclass
class GNNConfig:
    hidden: int = 64
    layers: int = 4
    aux_weight: float = 0.3
    lr: float = 2e-3
    weight_decay: float = 1e-5
    batch_size: int = 32
    epochs: int = 150
    patience: int = 20
    min_epochs: int = 0               # no early stopping before this epoch
    outlier_factor: float = 3.0       # convergence rule: retrain a member whose best val z-MSE > factor x median
    max_retrain: int = 3
    ensemble_size: int = 5
    grad_clip: float = 5.0
    # online last-layer fine-tuning
    ft_method: str = "ridge"          # "ridge" (closed-form last layer) | "adam" (whole head, mini-batch)
    ft_ridge: float = 0.1             # relative ridge strength towards the pre-trained last-layer weights
    ft_lr: float = 1e-3
    ft_epochs: int = 30
    ft_batch_size: int = 64
    ft_replay_ratio: float = 1.0      # replayed pre-training embeddings per archive sample
    n_replay: int = 1024              # pre-training states whose embeddings are stored with the model


class EdgeMPNN(nn.Module):
    def __init__(self, n_node, n_link_static, n_link_state, n_glob, hidden=64, layers=4):
        super().__init__()
        H = hidden
        self.node_enc = _mlp(n_node, H, H)
        self.edge_enc = _mlp(n_link_static + n_link_state, H, H)
        self.glob_enc = _mlp(n_glob, H, H)
        self.msg = nn.ModuleList([_mlp(3 * H, H, H) for _ in range(layers)])
        self.upd = nn.ModuleList([_mlp(4 * H, H, H) for _ in range(layers)])
        self.gup = nn.ModuleList([_mlp(3 * H, H, H) for _ in range(layers)])
        self.ln_e = nn.ModuleList([nn.LayerNorm(H) for _ in range(layers)])
        self.ln_h = nn.ModuleList([nn.LayerNorm(H) for _ in range(layers)])
        self.ln_g = nn.ModuleList([nn.LayerNorm(H) for _ in range(layers)])
        self.flow_head = _mlp(H, H, 1)
        self.contrib = _mlp(H, H, H)
        self.head = _mlp(3 * H, H, 1)

    def body(self, node_x, link_static, src, dst, deg_in, deg_out, link_state, glob):
        B, L, _ = link_state.shape
        N = node_x.shape[0]
        h = self.node_enc(node_x).unsqueeze(0).expand(B, N, -1)
        e = self.edge_enc(torch.cat([link_static.unsqueeze(0).expand(B, L, -1), link_state], -1))
        g = self.glob_enc(glob)
        for k in range(len(self.msg)):
            m = self.msg[k](torch.cat([h[:, src], h[:, dst], e], -1))
            e = self.ln_e[k](e + m)
            agg_in = torch.zeros_like(h).index_add_(1, dst, m) / deg_in
            agg_out = torch.zeros_like(h).index_add_(1, src, m) / deg_out
            h = self.ln_h[k](h + self.upd[k](torch.cat([h, agg_in, agg_out, g.unsqueeze(1).expand(B, N, -1)], -1)))
            g = self.ln_g[k](g + self.gup[k](torch.cat([g, h.mean(1), e.mean(1)], -1)))
        r = torch.cat([self.contrib(e).mean(1), h.mean(1), g], -1)
        return r, e

    def forward(self, node_x, link_static, src, dst, deg_in, deg_out, link_state, glob):
        r, e = self.body(node_x, link_static, src, dst, deg_in, deg_out, link_state, glob)
        return self.head(r).squeeze(-1), self.flow_head(e).squeeze(-1)


class GraphTensors:
    """Static graph tensors on a device."""

    def __init__(self, sg, device):
        self.device = device
        self.node_x = torch.as_tensor(sg.node_x, device=device)
        self.link_static = torch.as_tensor(sg.link_x, device=device)
        self.src = torch.as_tensor(sg.src, device=device, dtype=torch.long)
        self.dst = torch.as_tensor(sg.dst, device=device, dtype=torch.long)
        N = sg.n_nodes
        din = np.bincount(sg.dst, minlength=N).astype(np.float32)
        dout = np.bincount(sg.src, minlength=N).astype(np.float32)
        self.deg_in = torch.as_tensor(np.maximum(din, 1.0), device=device).view(1, N, 1)
        self.deg_out = torch.as_tensor(np.maximum(dout, 1.0), device=device).view(1, N, 1)

    def args(self):
        return self.node_x, self.link_static, self.src, self.dst, self.deg_in, self.deg_out


class Normalizer:
    def __init__(self, ls_mean, ls_std, g_mean, g_std, y_scale, vc_mean, vc_std):
        self.ls_mean, self.ls_std = np.asarray(ls_mean, np.float32), np.asarray(ls_std, np.float32)
        self.g_mean, self.g_std = np.asarray(g_mean, np.float32), np.asarray(g_std, np.float32)
        self.y_scale = float(y_scale)
        self.vc_mean, self.vc_std = float(vc_mean), float(vc_std)

    @staticmethod
    def fit(link_state, glob, y, vc):
        ls = link_state.reshape(-1, link_state.shape[-1])
        return Normalizer(ls.mean(0), ls.std(0) + 1e-6, glob.mean(0), glob.std(0) + 1e-6,
                          max(float(np.median(np.abs(y))), 1e-4), float(vc.mean()), float(vc.std() + 1e-6))

    def ls(self, x):
        return ((x - self.ls_mean) / self.ls_std).astype(np.float32)

    def g(self, x):
        return ((x - self.g_mean) / self.g_std).astype(np.float32)

    def z(self, y):
        return np.arcsinh(np.asarray(y) / self.y_scale).astype(np.float32)

    def y(self, z):
        return np.sinh(np.asarray(z, dtype=np.float64)) * self.y_scale

    def to_dict(self):
        return dict(ls_mean=self.ls_mean.tolist(), ls_std=self.ls_std.tolist(), g_mean=self.g_mean.tolist(),
                    g_std=self.g_std.tolist(), y_scale=self.y_scale, vc_mean=self.vc_mean, vc_std=self.vc_std)

    @staticmethod
    def from_dict(d):
        return Normalizer(d["ls_mean"], d["ls_std"], d["g_mean"], d["g_std"], d["y_scale"], d["vc_mean"],
                          d["vc_std"])


def _batches(n, bs, rng, shuffle=True):
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


class GNNEnsemble:
    """Deep ensemble of EdgeMPNN surrogates for one network."""

    def __init__(self, sg, cfg: GNNConfig, n_link_state: int, n_glob: int, device=None, seed: int = 0):
        self.sg, self.cfg = sg, cfg
        self.device = device or get_device()
        self.gt = GraphTensors(sg, self.device)
        self.n_link_state, self.n_glob = n_link_state, n_glob
        self.members = []
        for m in range(cfg.ensemble_size):
            torch.manual_seed(seed * 1000 + m)
            self.members.append(EdgeMPNN(sg.node_x.shape[1], sg.link_x.shape[1], n_link_state, n_glob,
                                         cfg.hidden, cfg.layers).to(self.device))
        self.norm: Normalizer | None = None
        self.history = []
        self.replay_emb = None     # float32 [M, R, 3H]
        self.replay_z = None       # float32 [R]

    # ---------------- training ----------------------------------------------------------------------------------
    def _prepare(self, data, train_idx):
        if self.norm is None:
            self.norm = Normalizer.fit(data["link_state"][train_idx], data["glob"][train_idx], data["y"][train_idx],
                                       data["vc"][train_idx])
        return (self.norm.ls(data["link_state"]), self.norm.g(data["glob"]), self.norm.z(data["y"]),
                ((data["vc"] - self.norm.vc_mean) / self.norm.vc_std).astype(np.float32))

    def _train_member(self, model, mi, rng, arrays, train_idx, val_idx, log, tag=""):
        ls_all, g_all, z_all, vc_all = arrays
        dev = self.device
        gargs = self.gt.args()

        def T(a, idx):
            return torch.as_tensor(a[idx], device=dev)

        opt = torch.optim.AdamW(model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.cfg.epochs, eta_min=self.cfg.lr * 0.02)
        best, best_state, bad = math.inf, None, 0
        t0 = time.time()
        ep = 0
        for ep in range(self.cfg.epochs):
            model.train()
            tr = 0.0
            for b in _batches(len(train_idx), self.cfg.batch_size, rng):
                idx = train_idx[b]
                zh, fh = model(*gargs, T(ls_all, idx), T(g_all, idx))
                loss = torch.mean((zh - T(z_all, idx)) ** 2) + self.cfg.aux_weight * torch.mean(
                    (fh - T(vc_all, idx)) ** 2)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), self.cfg.grad_clip)
                opt.step()
                tr += loss.item() * len(idx)
            sched.step()
            model.eval()
            with torch.no_grad():
                vl = 0.0
                for b in _batches(len(val_idx), 256, rng, shuffle=False):
                    idx = val_idx[b]
                    zh, _ = model(*gargs, T(ls_all, idx), T(g_all, idx))
                    vl += torch.sum((zh - T(z_all, idx)) ** 2).item()
                vl /= max(len(val_idx), 1)
            self.history.append(dict(member=mi, attempt=tag or "initial", epoch=ep, train_loss=tr / len(train_idx),
                                     val_z_mse=vl, seconds=time.time() - t0))
            if vl < best - 1e-7:
                best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= self.cfg.patience and ep + 1 >= self.cfg.min_epochs:
                    break
        model.load_state_dict(best_state)
        model.eval()
        log(f"  member {mi}{(' ' + tag) if tag else ''}: best val z-MSE {best:.5f} after {ep + 1} epochs "
            f"({time.time() - t0:.1f}s)")
        return best

    def fit(self, data: dict, train_idx: np.ndarray, val_idx: np.ndarray, seed: int = 0, log=print):
        """data: link_state [S,L,F], glob [S,G], y [S], vc [S,L]. Trains every member, then applies the convergence
        rule (repair_outliers), then stores the replay embeddings."""
        arrays = self._prepare(data, train_idx)
        self.member_val = []
        for mi, model in enumerate(self.members):
            rng = np.random.default_rng(seed * 7919 + mi)
            self.member_val.append(self._train_member(model, mi, rng, arrays, train_idx, val_idx, log))
        self.repair_outliers(data, train_idx, val_idx, seed=seed, log=log, arrays=arrays)
        return self

    def repair_outliers(self, data, train_idx, val_idx, seed=0, log=print, arrays=None, member_val=None):
        """Convergence rule: a member whose best validation z-MSE exceeds `outlier_factor` x the median of the members
        is retrained from a new random initialisation (up to `max_retrain` attempts; the best attempt is kept).
        Afterwards the replay embeddings are recomputed. Returns the list of retraining events."""
        arrays = arrays if arrays is not None else self._prepare(data, train_idx)
        if member_val is not None:
            self.member_val = list(member_val)
        events = []
        med = float(np.median(self.member_val))
        for mi in range(len(self.members)):
            attempt = 0
            while self.member_val[mi] > self.cfg.outlier_factor * med and attempt < self.cfg.max_retrain:
                attempt += 1
                torch.manual_seed(seed * 1000 + mi + 7919 * attempt)
                cand = EdgeMPNN(self.sg.node_x.shape[1], self.sg.link_x.shape[1], self.n_link_state, self.n_glob,
                                self.cfg.hidden, self.cfg.layers).to(self.device)
                rng = np.random.default_rng(seed * 7919 + mi + 104729 * attempt)
                v = self._train_member(cand, mi, rng, arrays, train_idx, val_idx, log, tag=f"retrain{attempt}")
                events.append(dict(member=mi, attempt=attempt, old_val=self.member_val[mi], new_val=v,
                                   median=med, kept=v < self.member_val[mi]))
                if v < self.member_val[mi]:
                    self.members[mi] = cand
                    self.member_val[mi] = v
        self.retrain_events = events
        rng = np.random.default_rng(seed + 99)
        ridx = rng.choice(train_idx, size=min(self.cfg.n_replay, len(train_idx)), replace=False)
        self.replay_emb = self.embed(data["link_state"][ridx], data["glob"][ridx])
        self.replay_z = arrays[2][ridx]
        return events

    # ---------------- inference ---------------------------------------------------------------------------------
    @torch.no_grad()
    def embed(self, link_state: np.ndarray, glob: np.ndarray, batch: int = 256) -> np.ndarray:
        """Frozen-body read-out embeddings of every member: float32 [M, S, 3H]."""
        S = link_state.shape[0]
        out = np.zeros((len(self.members), S, 3 * self.cfg.hidden), dtype=np.float32)
        gargs = self.gt.args()
        # bound the largest intermediate tensor ([batch, links, 3H] floats) to ~100 MB on large graphs
        L = link_state.shape[1]
        batch = int(min(batch, max(4, 2.5e7 // (L * 3 * self.cfg.hidden))))
        for i in range(0, S, batch):
            ls = torch.as_tensor(self.norm.ls(link_state[i:i + batch]), device=self.device)
            g = torch.as_tensor(self.norm.g(glob[i:i + batch]), device=self.device)
            for mi, model in enumerate(self.members):
                model.eval()
                r, _ = model.body(*gargs, ls, g)
                out[mi, i:i + batch] = r.cpu().numpy()
        return out

    @torch.no_grad()
    def head_y(self, emb: np.ndarray) -> np.ndarray:
        """Heads applied to cached embeddings [M, S, 3H] -> y [M, S]."""
        out = np.zeros(emb.shape[:2])
        for mi, model in enumerate(self.members):
            z = model.head(torch.as_tensor(emb[mi], device=self.device)).squeeze(-1)
            out[mi] = self.norm.y(z.cpu().numpy())
        return out

    def predict_y(self, link_state: np.ndarray, glob: np.ndarray) -> np.ndarray:
        """Per-member predictions of y -> array [M, S]."""
        return self.head_y(self.embed(link_state, glob))

    @torch.no_grad()
    def predict_flows(self, link_state, glob):
        ls = torch.as_tensor(self.norm.ls(link_state), device=self.device)
        g = torch.as_tensor(self.norm.g(glob), device=self.device)
        fl = []
        for model in self.members:
            _, f = model(*self.gt.args(), ls, g)
            fl.append(f.cpu().numpy() * self.norm.vc_std + self.norm.vc_mean)
        return np.stack(fl)

    # ---------------- online last-layer fine-tuning ------------------------------------------------------------
    def fine_tune_heads(self, emb: np.ndarray, y: np.ndarray, rng: np.random.Generator):
        """Train only the member heads on archive embeddings [M, S, 3H] and exact y [S], mixed with replayed
        pre-training embeddings (limits forgetting). Each member keeps its own head (diversity is preserved)."""
        z = self.norm.z(y)
        S = len(z)
        for mi, model in enumerate(self.members):
            e_m, z_m = emb[mi], z
            if self.replay_emb is not None and self.cfg.ft_replay_ratio > 0:
                k = min(self.replay_emb.shape[1], int(math.ceil(self.cfg.ft_replay_ratio * S)))
                ridx = rng.choice(self.replay_emb.shape[1], size=k, replace=False)
                e_m = np.concatenate([e_m, self.replay_emb[mi, ridx]])
                z_m = np.concatenate([z_m, self.replay_z[ridx]])
            E = torch.as_tensor(e_m, device=self.device)
            Z = torch.as_tensor(z_m, device=self.device)
            if self.cfg.ft_method == "ridge":
                with torch.no_grad():
                    phi = model.head[:-1](E).double()
                    Phi = torch.cat([phi, torch.ones(len(phi), 1, dtype=phi.dtype, device=phi.device)], 1)
                    last = model.head[-1]
                    w0 = torch.cat([last.weight.view(-1), last.bias.view(-1)]).double()
                    A = Phi.T @ Phi
                    lam = self.cfg.ft_ridge * float(A.diagonal().mean()) + 1e-12
                    rhs = Phi.T @ Z.double() + lam * w0
                    w = torch.linalg.solve(A + lam * torch.eye(A.shape[0], dtype=A.dtype, device=A.device), rhs)
                    last.weight.copy_(w[:-1].view_as(last.weight).to(last.weight.dtype))
                    last.bias.copy_(w[-1:].to(last.bias.dtype))
                continue
            opt = torch.optim.Adam(model.head.parameters(), lr=self.cfg.ft_lr)
            for _ in range(self.cfg.ft_epochs):
                for b in _batches(len(z_m), self.cfg.ft_batch_size, rng):
                    bt = torch.as_tensor(b, device=self.device)
                    loss = torch.mean((model.head(E[bt]).squeeze(-1) - Z[bt]) ** 2)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

    # ---------------- persistence -------------------------------------------------------------------------------
    def state_dict(self):
        return dict(cfg=asdict(self.cfg), norm=self.norm.to_dict(), n_link_state=self.n_link_state,
                    n_glob=self.n_glob, members=[m.state_dict() for m in self.members],
                    replay_emb=self.replay_emb, replay_z=self.replay_z,
                    member_val=getattr(self, "member_val", None), retrain_events=getattr(self, "retrain_events", None))

    def save(self, path):
        torch.save(self.state_dict(), path)

    @staticmethod
    def load(path, sg, device=None) -> "GNNEnsemble":
        d = torch.load(path, map_location="cpu", weights_only=False)
        ens = GNNEnsemble(sg, GNNConfig(**d["cfg"]), d["n_link_state"], d["n_glob"], device=device)
        ens.norm = Normalizer.from_dict(d["norm"])
        for m, sd in zip(ens.members, d["members"]):
            m.load_state_dict(sd)
            m.eval()
        ens.replay_emb, ens.replay_z = d.get("replay_emb"), d.get("replay_z")
        ens.member_val, ens.retrain_events = d.get("member_val"), d.get("retrain_events")
        return ens

    def clone(self) -> "GNNEnsemble":
        """Independent copy for one optimization run (only the heads change during a run)."""
        c = GNNEnsemble.__new__(GNNEnsemble)
        c.sg, c.cfg, c.device, c.gt = self.sg, self.cfg, self.device, self.gt
        c.n_link_state, c.n_glob, c.norm, c.history = self.n_link_state, self.n_glob, self.norm, []
        c.replay_emb, c.replay_z = self.replay_emb, self.replay_z
        c.members = [copy.deepcopy(m) for m in self.members]
        return c
