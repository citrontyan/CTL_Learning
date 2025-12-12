from typing import Any, Dict, Iterable, Set, Tuple, Optional, List
from IO import read_from_file
from CTL import CTLFormula, CTLType
from Kripke import KripkeStructure
import torch
import torch.nn as nn
import torch.optim as optim
import math
import argparse
import sys
import os
import random
from typing import Dict
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
import time
import csv
from pathlib import Path

class DiffCTLModel(nn.Module):
    """
    简化的可微 CTL 模型（参数化 N_F 位置，N_P 命题）。
    仅实现节点概率参数与算子参数、右子节点分配概率。
    """

    def __init__(self, N_F: int, propositions: List[str], device=None):
        super().__init__()
        self.N_F = N_F
        self.propositions = list(propositions)
        self.N_P = len(propositions)
        self.device = device or torch.device("cpu")

        # proposition logits (N_F x N_P)
        self.theta_P_logits = nn.Parameter(torch.randn(N_F, self.N_P, device=self.device) * 0.1)

        # operator logits (sigmoid)
        self.theta_neg_logit = nn.Parameter(torch.randn(N_F, device=self.device) * 0.1)
        self.theta_and_logit = nn.Parameter(torch.randn(N_F, device=self.device) * 0.1)
        self.theta_ex_logit = nn.Parameter(torch.randn(N_F, device=self.device) * 0.1)
        self.theta_eg_logit = nn.Parameter(torch.randn(N_F, device=self.device) * 0.1)
        self.theta_eu_logit = nn.Parameter(torch.randn(N_F, device=self.device) * 0.1)
        self.theta_none_logit = nn.Parameter(torch.randn(N_F, device=self.device) * 0.1)

        # right child logits (N_F x N_F) - will apply mask later
        self.theta_right_logits = nn.Parameter(torch.randn(N_F, N_F, device=self.device) * 0.1)

        self.to(self.device)

    def forward(self, apply_constraints: bool = True):
        # convert logits to probabilities
        # If constraints enabled: return probabilities/safe values; else return raw logits
        if apply_constraints:
            theta=torch.softmax(torch.cat((self.theta_P_logits,
                                    self.theta_neg_logit.unsqueeze(dim=-1),
                                    self.theta_and_logit.unsqueeze(dim=-1),
                                    self.theta_ex_logit.unsqueeze(dim=-1),
                                    self.theta_eg_logit.unsqueeze(dim=-1),
                                    self.theta_eu_logit.unsqueeze(dim=-1),
                                    self.theta_none_logit.unsqueeze(dim=-1)),
                                    dim=-1),
                            dim=-1)
            P_num=self.theta_P_logits.shape[-1]
            theta_P=theta[:, :P_num]
            theta_neg=theta[:, P_num]
            theta_and=theta[:, P_num+1]
            theta_ex=theta[:, P_num+2]
            theta_eg=theta[:, P_num+3]
            theta_eu=theta[:, P_num+4]
            theta_none=theta[:, P_num+5]
        else:
            # return logits directly (not squashed); numerical_labeling will handle conversion if needed
            theta_P = self.theta_P_logits
            theta_neg = self.theta_neg_logit
            theta_and = self.theta_and_logit
            theta_ex = self.theta_ex_logit
            theta_eg = self.theta_eg_logit
            theta_eu = self.theta_eu_logit
            theta_none = self.theta_none_logit

        # The right child probabilities should be zero where j <= i+1 (pre-order constraint)
        # We'll mask those positions (set logits to -inf before softmax). For simplicity, apply softmax across last dim.
        mask = torch.ones_like(self.theta_right_logits) * -1e9
        for i in range(self.N_F):
            for j in range(self.N_F):
                if j > i + 1:  # allow only children after i+1
                    mask[i, j] = 0.0
        right_logits_masked = self.theta_right_logits + mask
        # softmax along child index to get distribution (but sum might be <1 if softmax over -inf rows)
        if apply_constraints:
            theta_right = torch.softmax(right_logits_masked, dim=1)
        else:
            # return raw logits for right child, let downstream convert if desired
            theta_right = self.theta_right_logits

        return {
            "theta_P": theta_P,
            "theta_neg": theta_neg,
            "theta_and": theta_and,
            "theta_ex": theta_ex,
            "theta_eg": theta_eg,
            "theta_eu": theta_eu,
            "theta_none": theta_none,
            "theta_right": theta_right
            , "theta_is_logits": not apply_constraints
        }


def product_approx(vec: torch.Tensor, method: int = 3, tau: float = 1e-2, eps: float = 1e-8):
    """
    product_approx: approximates product across last dim.
    method:
      1: harmonic mean approximation
      2: soft-min approx
      3: log-sum-exp exact (logprod)
    vec shape (..., n)
    returns: prod across last dimension
    """
    if method == 1:
        inv = 1.0 / (vec + eps)
        hm = 1.0 / inv.mean(dim=-1)
        return hm
    elif method == 2:
        # # soft-min of x_i equals: -tau*log(mean(exp(-x_i/tau)))
        # # But we need product, and transforming product to exp(sum(log x_i)), we may try soft-min on logs
        # logs = torch.log(vec + eps)
        # sm = -tau * torch.log(torch.mean(torch.exp(-logs / tau), dim=-1) + 1e-12)
        # return torch.exp(sm)
        exps = torch.exp(vec / tau * (-1.0))
        return -tau * torch.log(torch.mean(exps, dim=-1))
    else:
        # logprod exact
        return torch.exp(torch.sum(torch.log(vec + eps), dim=-1))


def numerical_labeling(theta: dict, s0: torch.Tensor, R: torch.Tensor, L: torch.Tensor,
                       N_F: int, niter: int = None, prod_method: int = 3, tau: float = 1e-2, eps: float = 1e-8):
    """
    Vectorized version of Algorithm nla for single Kripke structure
    theta: dict of tensors returned from model.forward()
    s0: (N_S,) initial vector (0/1)
    R: (N_S,N_S) adjacency matrix (0/1)
    L: (N_S,N_P) labeling matrix (0/1)
    returns: s_phi: (N_S,) satisfaction vector for root at pos 0
    Also returns S: (N_F, N_S)
    """
    N_S = s0.shape[0]
    if niter is None:
        niter = N_S
    # Avoid in-place updates on a tensor used in autograd by keeping per-row tensors
    S_rows: List[Optional[torch.Tensor]] = [None] * N_F
    zero_row = torch.zeros((N_S,), device=s0.device, dtype=torch.float32)

    theta_P = theta["theta_P"]  # (N_F, N_P)
    # atomic satisfaction vectors: L @ theta_P[i]
    # produce base atomic contributions
    atom_vals = torch.matmul(L, theta_P.t())  # (N_S, N_F) -> transpose to (N_F, N_S)
    atom_vals = atom_vals.t()  # (N_F, N_S)

    for i in reversed(range(N_F)):
        # left child is i+1 if exists
        if i + 1 < N_F and S_rows[i + 1] is not None:
            s_left = S_rows[i + 1]
        else:
            s_left = zero_row

        # right child computed as weighted sum theta_right[i,j] * S[j]
        theta_right = theta["theta_right"][i]  # (N_F,)
        if i + 2 < N_F:
            right_indices = [j for j in range(i + 2, N_F) if S_rows[j] is not None]
            if right_indices:
                weights = theta_right[right_indices]  # (k,)
                s_children = torch.stack([S_rows[j] for j in right_indices], dim=0)  # (k, N_S)
                s_right = (weights.unsqueeze(1) * s_children).sum(dim=0)
            else:
                s_right = zero_row
        else:
            s_right = zero_row

        s_neg = 1.0 - s_left
        s_and = s_left * s_right

        # s_ex: 1 - prod_k (1 - R * s_left)
        mat = R * s_left.unsqueeze(0)  # R[j,k] * s_left[k]
        s_ex = 1.0 - product_approx(1.0 - mat, method=prod_method, tau=tau, eps=eps)  # (N_S,)

        # s_eg: fixed point
        s_eg = s_left.clone()
        for _ in range(niter):
            mat_eg = R * s_eg.unsqueeze(0)
            update = s_eg * (1.0 - product_approx(1.0 - mat_eg, method=prod_method, tau=tau, eps=eps).squeeze(-1))
            if torch.allclose(update, s_eg, atol=1e-6):
                s_eg = update
                break
            s_eg = update

        # s_eu fixed point
        s_eu = s_right.clone()
        for _ in range(niter):
            mat_eu = R * s_eu.unsqueeze(0)
            expansion = s_left * (1.0 - product_approx(1.0 - mat_eu, method=prod_method, tau=tau, eps=eps).squeeze(-1))
            update = 1.0 - (1.0 - s_eu) * (1.0 - expansion)
            if torch.allclose(update, s_eu, atol=1e-6):
                s_eu = update
                break
            s_eu = update

        # now aggregate based on operator probs
        s_atom = atom_vals[i, :]

        # construct per-position operator distribution including proposition vs none
        op_logits = torch.stack([
            theta["theta_none"][i].unsqueeze(0),
            theta["theta_neg"][i].unsqueeze(0),
            theta["theta_and"][i].unsqueeze(0),
            theta["theta_ex"][i].unsqueeze(0),
            theta["theta_eg"][i].unsqueeze(0),
            theta["theta_eu"][i].unsqueeze(0),
        ]).squeeze()
        op_probs = torch.softmax(op_logits, dim=0)  # (6,)
        p_none, p_neg, p_and, p_ex, p_eg, p_eu = op_probs

        s_total = p_none * zero_row + p_neg * s_neg + p_and * s_and + p_ex * s_ex + p_eg * s_eg + p_eu * s_eu + (1.0 - (p_none + p_neg + p_and + p_ex + p_eg + p_eu)) * s_atom
        # clamp to [0,1] for numerical stability, store as new tensor (avoid in-place)
        s_total = torch.clamp(s_total, 0.0, 1.0)

        # store computed satisfaction vector in list (no in-place writes on shared tensor)
        S_rows[i] = s_total

    # stack rows to form S for potential external usage
    S = torch.stack([r if r is not None else zero_row for r in S_rows], dim=0)
    s_phi = S_rows[0] if S_rows[0] is not None else zero_row
    return s_phi, S


def numerical_labeling_batch(theta: dict, s0_batch: torch.Tensor, R_batch: torch.Tensor, L_batch: torch.Tensor,
                             N_F: int, niter: int = None, prod_method: int = 3, tau: float = 1e-2, eps: float = 1e-8):
    """
    Batch version of numerical_labeling:
    s0_batch: (B, N_S)
    R_batch: (B, N_S, N_S)
    L_batch: (B, N_S, N_P)
    returns:
        s_phi: (B, N_S) satisfaction vectors for batch
        S: (B, N_F, N_S)
    """
    B = s0_batch.shape[0]
    N_S = s0_batch.shape[1]
    if niter is None:
        niter = N_S

    S_rows: List[Optional[torch.Tensor]] = [None] * N_F
    zero_row = torch.zeros((B, N_S), device=s0_batch.device, dtype=torch.float32)

    theta_P = theta["theta_P"]  # (N_F, N_P)
    # atom_vals: (B, N_S, N_F) -> permute to (B, N_F, N_S)
    atom_vals = torch.matmul(L_batch, theta_P.t()).permute(0, 2, 1)  # (B, N_F, N_S)

    for i in reversed(range(N_F)):
        # left child is i+1 if exists
        if i + 1 < N_F and S_rows[i + 1] is not None:
            s_left = S_rows[i + 1]  # (B, N_S)
        else:
            s_left = zero_row

        # right child computed as weighted sum theta_right[i, j] * S_rows[j]
        theta_right = theta["theta_right"][i]  # (N_F,)
        if i + 2 < N_F:
            right_indices = [j for j in range(i + 2, N_F) if S_rows[j] is not None]
            if right_indices:
                weights = theta_right[right_indices]  # (k,)
                s_children = torch.stack([S_rows[j] for j in right_indices], dim=0)  # (k, B, N_S)
                s_right = (weights[:, None, None] * s_children).sum(dim=0)  # (B, N_S)
            else:
                s_right = zero_row
        else:
            s_right = zero_row

        s_neg = 1.0 - s_left
        s_and = s_left * s_right

        # s_ex: 1 - prod_k (1 - R * s_left)
        mat = R_batch * s_left.unsqueeze(1)  # (B, N_S, N_S): R[j,k]*s_left[k]
        s_ex = 1.0 - product_approx(1.0 - mat, method=prod_method, tau=tau, eps=eps)  # (B, N_S)

        # s_eg fixed point
        s_eg = s_left.clone()
        for _ in range(niter):
            mat_eg = R_batch * s_eg.unsqueeze(1)
            update = s_eg * (1.0 - product_approx(1.0 - mat_eg, method=prod_method, tau=tau, eps=eps))
            if torch.allclose(update, s_eg, atol=1e-6):
                s_eg = update
                break
            s_eg = update

        # s_eu fixed point
        s_eu = s_right.clone()
        for _ in range(niter):
            mat_eu = R_batch * s_eu.unsqueeze(1)
            expansion = s_left * (1.0 - product_approx(1.0 - mat_eu, method=prod_method, tau=tau, eps=eps))
            update = 1.0 - (1.0 - s_eu) * (1.0 - expansion)
            if torch.allclose(update, s_eu, atol=1e-6):
                s_eu = update
                break
            s_eu = update

        s_atom = atom_vals[:, i, :]  # (B, N_S)

        # op probs (shared across batch)
        # op_logits = torch.stack([
        #     theta["theta_none"][i].unsqueeze(0),
        #     theta["theta_neg"][i].unsqueeze(0),
        #     theta["theta_and"][i].unsqueeze(0),
        #     theta["theta_ex"][i].unsqueeze(0),
        #     theta["theta_eg"][i].unsqueeze(0),
        #     theta["theta_eu"][i].unsqueeze(0),
        # ]).squeeze()
        # op_probs = torch.softmax(op_logits, dim=0)  # (6,)
        # p_none, p_neg, p_and, p_ex, p_eg, p_eu = op_probs
        p_none, p_neg, p_and, p_ex, p_eg, p_eu = theta["theta_none"][i], theta["theta_neg"][i], theta["theta_and"][i], theta["theta_ex"][i], theta["theta_eg"][i], theta["theta_eu"][i]

        # s_total = p_none * zero_row + p_neg * s_neg + p_and * s_and + p_ex * s_ex + p_eg * s_eg + p_eu * s_eu + (1.0 - (p_none + p_neg + p_and + p_ex + p_eg + p_eu)) * s_atom
        s_total = p_none * zero_row + p_neg * s_neg + p_and * s_and + p_ex * s_ex + p_eg * s_eg + p_eu * s_eu + s_atom
        s_total = torch.clamp(s_total, 0.0, 1.0)
        S_rows[i] = s_total

    # Stack to (B, N_F, N_S)
    S = torch.stack([r if r is not None else zero_row for r in S_rows], dim=1)
    s_phi = S[:, 0, :]  # (B, N_S) root at pos 0
    return s_phi, S


class DifferentiableCTLLearner:
    def __init__(self, N_F: int, propositions: List[str], device=None, lr: float = 1e-2, reg_lambda: float = 1e-2,
                 writer: Optional[SummaryWriter] = None, save_dir: Optional[str] = None, save_every: int = 10,
                 theta_forward_constraints: bool = False, decode_n_iter: int = 1000):
        self.device = device or torch.device("cpu")
        self.N_F = N_F
        self.props = propositions
        self.model = DiffCTLModel(N_F, propositions, device=self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.reg_lambda = reg_lambda
        # tensorboard writer and checkpointing
        self.writer = writer
        self.save_dir = save_dir
        self.save_every = save_every
        if self.save_dir is not None:
            os.makedirs(self.save_dir, exist_ok=True)
        # whether to apply forward constraints in model.forward
        self.theta_forward_constraints = bool(theta_forward_constraints)
        # decoding local-search iterations
        self.decode_n_iter = int(decode_n_iter)

    def train(self, dataset: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]],
               epochs: int = 200, batch_size: int = 1, shuffle: bool = True,
               gamma1: float = 0.3, gamma2: float = 0.3, eps: float = 1e-8, tau: float = 1e-2):
        """
        dataset: list of tuples (s0, R, L, label)
        now supports batching: batch_size > 1
        """
        bce = nn.BCELoss()
        # pre-stack dataset into tensors to accelerate batching
        s0_all = torch.stack([d[0] for d in dataset], dim=0).to(self.device).float()  # (N_D, N_S)
        R_all = torch.stack([d[1] for d in dataset], dim=0).to(self.device).float()    # (N_D, N_S, N_S)
        L_all = torch.stack([d[2] for d in dataset], dim=0).to(self.device).float()    # (N_D, N_S, N_P)
        labels_all = torch.tensor([float(d[3]) for d in dataset], device=self.device).float()  # (N_D,)

        N_D = s0_all.shape[0]
        for epoch in range(epochs):
            total_loss = 0.0
            self.model.train()
            # curriculum: product method per phase
            # Define phases using gamma1/gamma2 proportions
            g1 = max(0.0, min(1.0, gamma1))
            g2 = max(0.0, min(1.0, gamma2))
            sumg = g1 + g2
            if sumg > 1.0:
                # normalize if surpass 1
                g1 = g1 / sumg
                g2 = g2 / sumg
            phase1_end = int(g1 * epochs)
            phase2_end = int((g1 + g2) * epochs)
            if epoch < phase1_end:
                prod_method = 1
            elif epoch < phase2_end:
                prod_method = 2
            else:
                prod_method = 3
            
            # print(f"epoch: {epoch}, prod_method: {prod_method}")

            # shuffle indices for batching
            indices = torch.randperm(N_D) if shuffle else torch.arange(N_D)
            for start in range(0, N_D, batch_size):
                batch_idx = indices[start:start + batch_size]
                s0_batch = s0_all[batch_idx]  # (B, N_S)
                R_batch = R_all[batch_idx]    # (B, N_S, N_S)
                L_batch = L_all[batch_idx]    # (B, N_S, N_P)
                lbl_batch = labels_all[batch_idx]  # (B,)

                theta = self.model.forward(apply_constraints=self.theta_forward_constraints)
                s_phi_batch, S_batch = numerical_labeling_batch(theta, s0_batch, R_batch, L_batch, self.N_F, prod_method=prod_method, tau=tau, eps=eps)

                # predicted probability per example: product over initial states
                # avoid exact zeros
                pred_batch = torch.prod(1.0 - s0_batch * (1.0 - s_phi_batch) + eps, dim=1)  # (B,)
                loss = bce(pred_batch, lbl_batch)

                # add complete regularization terms as per paper (node, rchild, porder, ninc, spar, leaf, flen)
                reg = self.reg_lambda * self.compute_reg_terms(theta)
                loss = loss + reg

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                total_loss += loss.item() * s0_batch.shape[0]

            avg_loss = total_loss / N_D
            # TensorBoard logging
            if self.writer:
                self.writer.add_scalar("train/loss", avg_loss, epoch + 1)
                # log a reg term snapshot for inspection
                try:
                    with torch.no_grad():
                        theta = self.model.forward(apply_constraints=self.theta_forward_constraints)
                        reg_val = self.compute_reg_terms(theta).item()
                    self.writer.add_scalar("train/reg", reg_val, epoch + 1)
                except Exception:
                    pass

            if (epoch + 1) % (max(1, epochs // 10)) == 0:
                print(f"Epoch {epoch+1}/{epochs}, loss={avg_loss:.4f}")

            # Periodic evaluation and checkpoint saving
            if (epoch + 1) % max(1, self.save_every) == 0:
                # evaluate parametric accuracy on training set (best-effort)
                try:
                    param_acc = self.evaluate_parametric_accuracy(dataset, batch_size=min(32, N_D), tau=tau, eps=eps)
                    if self.writer:
                        self.writer.add_scalar("eval/param_acc", param_acc, epoch + 1)
                    print(f"Epoch {epoch+1} parametric acc: {param_acc:.4f}")
                except Exception:
                    pass

                # If raw dataset is passed, evaluate decoded formula
                # We do not assume dataset contains raw Kripke structures here, this is optional.
                # If dataset_raw has been given in caller and set as self.dataset_raw, evaluate
                if hasattr(self, "dataset_raw") and self.dataset_raw is not None:
                    try:
                        phi = self.decode(self.dataset_raw, N_iter=self.decode_n_iter)
                        decoded_acc = self.evaluate_decoded_accuracy(self.dataset_raw, phi)
                        if self.writer:
                            self.writer.add_scalar("eval/decoded_acc", decoded_acc, epoch + 1)
                        print(f"Epoch {epoch+1} decoded acc: {decoded_acc:.4f}")
                    except Exception:
                        pass

                # save checkpoint
                if self.save_dir is not None:
                    self.save_checkpoint(epoch + 1)

    def save_checkpoint(self, epoch: int, prefix: str = "checkpoint"):
        """保存模型/优化器/epoch检查点到 save_dir"""
        if self.save_dir is None:
            return
        path = os.path.join(self.save_dir, f"{prefix}_epoch_{epoch}.pt")
        ckpt = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "N_F": self.N_F,
            "props": self.props
        }
        torch.save(ckpt, path)
        if self.writer:
            self.writer.add_text("checkpoint", f"Saved {path}", epoch)
        print(f"Saved checkpoint: {path}")

    def decode(self, dataset_raw: Optional[List[Tuple[KripkeStructure, int]]] = None,
                N_iter: int = 1000, alpha: float = 0.9, seed: int = 0) -> CTLFormula:
        """
        Local-search based decoding as described in main.tex.
        Args:
            dataset_raw: list of (KripkeStructure, label) used for Check() evaluation
            N_iter: max no-improvement iterations (local-search)
            alpha: decay factor for selection weights
            seed: random seed for deterministic behavior
        Returns:
            Decoded CTLFormula (best found)
        """
        import random
        random.seed(seed)
        theta = self.model.forward(apply_constraints=self.theta_forward_constraints)
        # gather probabilities
        theta_P = theta["theta_P"].detach().cpu()  # (N_F, N_P)
        theta_right = theta["theta_right"].detach().cpu()  # (N_F, N_F)
        # operator probs
        # There are 6 choices: none, neg, and, ex, eg, eu
        op_probs_mat = torch.stack([
            theta["theta_none"].detach().cpu(),
            theta["theta_neg"].detach().cpu(),
            theta["theta_and"].detach().cpu(),
            theta["theta_ex"].detach().cpu(),
            theta["theta_eg"].detach().cpu(),
            theta["theta_eu"].detach().cpu()
        ], dim=0)  # (6, N_F)

        # helper: round continuous theta to discrete eta encoding per position
        def round_theta_to_eta():
            eta = []
            for i in range(self.N_F):
                # choose best proposition or operator or none
                prop_scores = theta_P[i]  # (N_P,)
                max_prop_val, max_prop_idx = torch.max(prop_scores, dim=0)
                op_scores = op_probs_mat[:, i]  # (6,)
                max_op_val, max_op_idx = torch.max(op_scores, dim=0)
                # compare
                if max_prop_val >= max_op_val:
                    # choose proposition
                    eta.append({"kind": "prop", "prop_idx": int(max_prop_idx)})
                else:
                    # choose operator/none
                    idx = int(max_op_idx)
                    if idx == 0:
                        eta.append({"kind": "none"})
                    elif idx == 1:
                        eta.append({"kind": "op", "op": "neg"})
                    elif idx == 2:
                        # binary operator AND - right child to be assigned by pre-order rules
                        # store op name but right-child is determined by pre-order
                        eta.append({"kind": "op", "op": "and"})
                    elif idx == 3:
                        eta.append({"kind": "op", "op": "ex"})
                    elif idx == 4:
                        eta.append({"kind": "op", "op": "eg"})
                    elif idx == 5:
                        eta.append({"kind": "op", "op": "eu"})
                    else:
                        eta.append({"kind": "none"})
            return eta

        # helper: build formula from eta (pre-order decode)
        def eta_to_formula(eta):
            N = len(eta)
            idx_used = set()

            def build(i):
                """returns (node_formula or None, next_index)"""
                if i >= N:
                    return None, i
                info = eta[i]
                if info["kind"] == "none":
                    return None, i + 1
                if info["kind"] == "prop":
                    prop_name = self.props[info["prop_idx"]]
                    node = CTLFormula.atom(prop_name)
                    idx_used.add(i)
                    return node, i + 1
                if info["kind"] == "op":
                    op = info["op"]
                    idx_used.add(i)
                    # unary
                    if op in ("neg", "ex", "eg"):
                        left_node, next_pos = build(i + 1)
                        if left_node is None:
                            # invalid unary subtree
                            return None, next_pos
                        if op == "neg":
                            return CTLFormula.not_(left_node), next_pos
                        elif op == "ex":
                            return CTLFormula.ex(left_node), next_pos
                        elif op == "eg":
                            return CTLFormula.eg(left_node), next_pos
                    elif op in ("and", "eu"):
                        # binary: left subtree starts at i+1, right subtree starts at next_pos after left subtree
                        left_node, after_left = build(i + 1)
                        if left_node is None:
                            # invalid left subtree
                            return None, after_left
                        right_node, after_right = build(after_left)
                        if right_node is None:
                            # invalid right subtree
                            return None, after_right
                        if op == "and":
                            return CTLFormula.and_(left_node, right_node), after_right
                        else:  # eu
                            return CTLFormula.eu(left_node, right_node), after_right
                # fallback
                return None, i + 1

            root, next_idx = build(0)
            # Verify that we used at least one node and the built tree consumed no contradictory nodes:
            if root is None:
                return None
            return root

        # helper: evaluate formula accuracy on dataset_raw
        def check_formula_acc(phi) -> float:
            if dataset_raw is None:
                # if no dataset provided, fallback to approximate count by greedy decode
                return 0.0
            correct = 0
            for ks, label in dataset_raw:
                try:
                    holds = phi.holds_on(ks)
                except Exception:
                    holds = False
                if (holds and label == 1) or (not holds and label == 0):
                    correct += 1
            return correct / len(dataset_raw) if dataset_raw else 0.0

        # helper: compute position uncertainty weight
        def pos_uncertainty(i):
            # compute probability of chosen representation
            # if prop chosen:
            info = eta_local[i]
            if info["kind"] == "prop":
                pmax = float(theta_P[i, info["prop_idx"]].item())
            elif info["kind"] == "none":
                pmax = float(op_probs_mat[0, i].item())
            elif info["kind"] == "op":
                op_to_idx = {"neg": 1, "and": 2, "ex": 3, "eg": 4, "eu": 5}
                pmax = float(op_probs_mat[op_to_idx[info["op"]], i].item())
            else:
                pmax = 0.0
            return 1.0 - pmax

        # helper: mutate eta at position k
        def mutate_eta(eta_in, k):
            eta_out = [dict(x) for x in eta_in]  # shallow copy per element
            # define mutation modes: change kind among 'none'/'prop'/'op' or change prop index or change op type
            curr = eta_out[k]
            choices = ["none", "prop", "op"]
            # select random new kind different from current
            possible_kinds = [c for c in choices if c != curr["kind"]]
            # 50% chance to keep same kind but alter parameters
            if random.random() < 0.3:
                # change param while keeping same kind if possible
                if curr["kind"] == "prop":
                    # pick another proposition index
                    pi = curr["prop_idx"]
                    N_P = self.model.N_P if hasattr(self.model, "N_P") else len(self.props)
                    new_pi = random.choice([x for x in range(len(self.props)) if x != pi])
                    eta_out[k] = {"kind": "prop", "prop_idx": new_pi}
                    return eta_out
                elif curr["kind"] == "op":
                    # pick different operator
                    ops = ["neg", "and", "ex", "eg", "eu"]
                    new_op = random.choice([op for op in ops if op != curr["op"]])
                    eta_out[k] = {"kind": "op", "op": new_op}
                    return eta_out
                else:
                    # none -> convert to prop or op
                    target_kind = random.choice(["prop", "op"])
                    if target_kind == "prop":
                        new_idx = random.randrange(len(self.props))
                        eta_out[k] = {"kind": "prop", "prop_idx": new_idx}
                    else:
                        new_op = random.choice(["neg", "and", "ex", "eg", "eu"])
                        eta_out[k] = {"kind": "op", "op": new_op}
                    return eta_out
            # else change kind randomly
            new_kind = random.choice(possible_kinds)
            if new_kind == "none":
                eta_out[k] = {"kind": "none"}
            elif new_kind == "prop":
                new_idx = random.randrange(len(self.props))
                eta_out[k] = {"kind": "prop", "prop_idx": new_idx}
            else:  # op
                new_op = random.choice(["neg", "and", "ex", "eg", "eu"])
                eta_out[k] = {"kind": "op", "op": new_op}
            return eta_out

        # initialize eta, phi, accuracy, weight vectors and counters
        eta_local = round_theta_to_eta()
        phi_best = eta_to_formula(eta_local)
        if phi_best is None:
            # fallback to greedy decode (previous logic)
            # reuse old greedy decode code for fallback:
            def greedy_decode():
                theta_local = self.model.forward(apply_constraints=self.theta_forward_constraints)
                tP = theta_local["theta_P"].detach().cpu().numpy()
                t_right = theta_local["theta_right"].detach().cpu().numpy()
                op_logits_local = torch.stack([
                    self.model.theta_none_logit,
                    self.model.theta_neg_logit,
                    self.model.theta_and_logit,
                    self.model.theta_ex_logit,
                    self.model.theta_eg_logit,
                    self.model.theta_eu_logit
                ], dim=0).detach().cpu().numpy()
                node_map = {}
                i = 0
                while i < self.N_F:
                    p_prop = int(np.argmax(tP[i]))
                    op_idx = int(np.argmax(op_logits_local[:, i]))
                    prop_name = self.props[p_prop]
                    if op_idx == 0:
                        node_map[i] = None
                    elif op_idx == 1:
                        left_idx = i + 1
                        left_node = node_map.get(left_idx)
                        if left_node is None:
                            left_node = CTLFormula.atom(prop_name)
                        node_map[i] = CTLFormula.not_(left_node)
                    elif op_idx == 2:
                        left_idx = i + 1 if i + 1 < self.N_F else None
                        right_idx = int(np.argmax(t_right[i]))
                        left_node = node_map.get(left_idx) if left_idx is not None else CTLFormula.atom(prop_name)
                        right_node = node_map.get(right_idx) if right_idx is not None else CTLFormula.atom(prop_name)
                        if left_node is None:
                            left_node = CTLFormula.atom(prop_name)
                        if right_node is None:
                            right_node = CTLFormula.atom(prop_name)
                        node_map[i] = CTLFormula.and_(left_node, right_node)
                    elif op_idx == 3:
                        left_idx = i + 1
                        left_node = node_map.get(left_idx) or CTLFormula.atom(prop_name)
                        node_map[i] = CTLFormula.ex(left_node)
                    elif op_idx == 4:
                        left_idx = i + 1
                        left_node = node_map.get(left_idx) or CTLFormula.atom(prop_name)
                        node_map[i] = CTLFormula.eg(left_node)
                    elif op_idx == 5:
                        left_idx = i + 1
                        right_idx = int(np.argmax(t_right[i]))
                        left_node = node_map.get(left_idx) or CTLFormula.atom(prop_name)
                        right_node = node_map.get(right_idx) or CTLFormula.atom(prop_name)
                        node_map[i] = CTLFormula.eu(left_node, right_node)
                    i += 1
                root = node_map.get(0)
                if root is None:
                    return CTLFormula.atom("true")
                return root
            import numpy as np
            phi_best = greedy_decode()

        # compute initial accuracy
        a_best = check_formula_acc(phi_best) if phi_best is not None else 0.0

        # counters and weights
        counts = [0] * self.N_F
        # initial weights = uncertainty 1 - pmax
        weights = []
        for i in range(self.N_F):
            weights.append(pos_uncertainty(i))
        # normalize into distribution
        wsum = sum(weights)
        if wsum == 0:
            probs = [1.0 / self.N_F] * self.N_F
        else:
            probs = [w / wsum for w in weights]

        it_no_improve = 0
        phi_current = phi_best
        eta_current = eta_local
        # Local search loop
        while it_no_improve < N_iter:
            phi_try = eta_to_formula(eta_current)
            if phi_try is None:
                # If invalid, treat as trivial formula
                phi_try = CTLFormula.atom("true")
            a_try = check_formula_acc(phi_try)
            if a_try > a_best:
                phi_best = phi_try
                a_best = a_try
                it_no_improve = 0
                # early break if perfect accuracy
                if abs(a_best - 1.0) < 1e-9:
                    break
            else:
                it_no_improve += 1

            # sample position by weights distribution
            k = random.choices(range(self.N_F), probs)[0]
            # mutate copy of eta_current at position k
            eta_next = mutate_eta(eta_current, k)
            # update counts and weights
            counts[k] += 1
            # recompute pos uncertainty for k, recompute weights
            # pmax for new kind at k:
            if eta_next[k]["kind"] == "prop":
                pmax_k = float(theta_P[k, eta_next[k]["prop_idx"]].item())
            elif eta_next[k]["kind"] == "none":
                pmax_k = float(op_probs_mat[0, k].item())
            else:
                op_to_idx_local = {"neg": 1, "and": 2, "ex": 3, "eg": 4, "eu": 5}
                pmax_k = float(op_probs_mat[op_to_idx_local[eta_next[k]["op"]], k].item())
            weights[k] = (alpha ** counts[k]) * (1.0 - pmax_k)
            wsum = sum(weights)
            if wsum <= 0:
                probs = [1.0 / self.N_F] * self.N_F
            else:
                probs = [w / wsum for w in weights]

            # update eta_current to mutated eta
            eta_current = eta_next

        # At end, return best formula found
        if phi_best is None:
            return CTLFormula.atom("true")
        return phi_best
    
    def compute_reg_terms(self, theta: dict) -> torch.Tensor:
        """
        Compute the sum of regularization losses as defined in main.tex:
         - L_node: ensure node probabilities sum to 1
         - L_rchild: ensure row-sum of right children equals and + eu indicators
         - L_porder: enforce theta_right[i,j] = 0 for j <= i+1 (pre-order)
         - L_ninc: enforce theta_none[i] <= theta_none[i+1]
         - L_spar: enforce single-parent per node: sum_i theta_right[i,j] <= 1
         - L_leaf: ensure leaf constraints: theta_none[i+1] + sum_k theta_right[k,i+1] = sum_p theta_P[i,p]
         - L_flen: last position constraint: theta_none[N_F-1] + sum_p theta_P[N_F-1,p] = 1
        """
        theta_P = theta["theta_P"]          # (N_F, N_P)
        theta_none = theta["theta_none"]    # (N_F,)
        theta_neg = theta["theta_neg"]
        theta_and = theta["theta_and"]
        theta_ex = theta["theta_ex"]
        theta_eg = theta["theta_eg"]
        theta_eu = theta["theta_eu"]
        theta_right = theta["theta_right"]  # (N_F, N_F)

        N_F = self.N_F

        # L_node: sum_p theta_P[i,p] + theta_none[i] + theta_neg[i] + theta_and[i] + theta_ex[i] + theta_eg[i] + theta_eu[i] = 1
        node_sum = theta_P.sum(dim=1) + theta_none + theta_neg + theta_and + theta_ex + theta_eg + theta_eu
        L_node = torch.sum((1.0 - node_sum) ** 2)

        # L_rchild: sum_j theta_right[i,j] = theta_and[i] + theta_eu[i]
        rchild_sum = theta_right.sum(dim=1)
        L_rchild = torch.sum((rchild_sum - (theta_and + theta_eu)) ** 2)

        # L_porder: theta_right[i, j] == 0 for j <= i+1 -> penalize square
        # Make mask where j <= i+1
        idxs = torch.arange(N_F, device=theta_right.device)
        mask = (idxs.unsqueeze(0) <= (idxs.unsqueeze(1) + 1).t())  # shape NxN, True where j <= i+1 (we compute j idx axis 1)
        # The above line may not align; simpler: mask[i,j] = 1 if j <= i+1
        i_idx = torch.arange(N_F, device=theta_right.device).unsqueeze(1)
        j_idx = torch.arange(N_F, device=theta_right.device).unsqueeze(0)
        porder_mask = (j_idx <= (i_idx + 1)).float()
        L_porder = torch.sum((theta_right * porder_mask) ** 2)

        # L_ninc: max(0, theta_none[i] - theta_none[i+1])^2
        if N_F >= 2:
            none_diff = theta_none[:-1] - theta_none[1:]
            none_violation = torch.clamp(none_diff, min=0.0)
            L_ninc = torch.sum(none_violation ** 2)
        else:
            L_ninc = torch.tensor(0.0, device=theta_right.device)

        # L_spar: for each j, max(0, sum_i theta_right[i,j] - 1)^2
        parent_sum = theta_right.sum(dim=0)
        spar_violation = torch.clamp(parent_sum - 1.0, min=0.0)
        L_spar = torch.sum(spar_violation ** 2)

        # L_leaf: for i from 0..N_F-2, theta_none[i+1] + sum_k theta_right[k, i+1] = sum_p theta_P[i,p]
        if N_F >= 2:
            # lhs for i: theta_none[i+1] + sum_k theta_right[k, i+1] = theta_none[1:] + column sum of right at col i+1
            rhs = theta_P.sum(dim=1)  # (N_F,)
            lhs = theta_none[1:] + theta_right.sum(dim=0)[1:]
            L_leaf = torch.sum((lhs - rhs[:-1]) ** 2)
        else:
            L_leaf = torch.tensor(0.0, device=theta_right.device)

        # L_flen: theta_none[N_F-1] + sum_p theta_P[N_F-1,p] = 1
        flen_lhs = theta_none[-1] + theta_P[-1, :].sum()
        L_flen = (flen_lhs - 1.0) ** 2

        # total
        total_reg = L_node + L_rchild + L_porder + L_ninc + L_spar + L_leaf + L_flen
        return total_reg

    def evaluate_parametric_accuracy(self, dataset_enc: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]],
                                     batch_size: int = 32, threshold: float = 0.5, tau: float = 1e-2, eps: float = 1e-8) -> float:
        """
        使用当前模型参数和数值标记算法在编码数据集上评估分类准确率。
        dataset_enc: list of (s0, R, L, label) with tensors on cpu
        """
        # stack into tensors for efficiency
        s0_all = torch.stack([d[0] for d in dataset_enc], dim=0).to(self.device).float()  # (N_D, N_S)
        R_all = torch.stack([d[1] for d in dataset_enc], dim=0).to(self.device).float()    # (N_D, N_S, N_S)
        L_all = torch.stack([d[2] for d in dataset_enc], dim=0).to(self.device).float()    # (N_D, N_S, N_P)
        lbl_all = torch.tensor([float(d[3]) for d in dataset_enc], device=self.device).float()  # (N_D,)
        N = s0_all.shape[0]
        correct = 0
        with torch.no_grad():
            theta = self.model.forward(apply_constraints=self.theta_forward_constraints)
            for start in range(0, N, batch_size):
                end = min(N, start + batch_size)
                s0_batch = s0_all[start:end]
                R_batch = R_all[start:end]
                L_batch = L_all[start:end]
                lbl_batch = lbl_all[start:end]
                s_phi_batch, _ = numerical_labeling_batch(theta, s0_batch, R_batch, L_batch, self.N_F, tau=tau, eps=eps)
                # predicted probability per example: product over initial states
                eps = 1e-8
                preds_prob = torch.prod(1.0 - s0_batch * (1.0 - s_phi_batch) + eps, dim=1)  # (B,)
                preds = (preds_prob >= threshold).float()
                correct += int((preds == lbl_batch).sum().item())
        return correct / max(1, N)

    def evaluate_decoded_accuracy(self, dataset_raw: List[Tuple[KripkeStructure, int]],
                                  phi: Optional[CTLFormula] = None, N_iter: Optional[int] = None) -> float:
        """
        对解码或给定的 CTLFormula 使用经典模型检测在原始 Kripke 数据集上评估分类准确率。
        Args:
            dataset_raw: list of (KripkeStructure, label) used for Check() evaluation
            N_iter: 可选的本地搜索最大无改进迭代次数；仅在 phi 为 None 时用于 decode。
        """
        if phi is None:
            # 若外部未指定 N_iter，默认使用实例属性 decode_n_iter
            iter_count = N_iter if N_iter is not None else getattr(self, "decode_n_iter", None)
            if iter_count is None:
                phi = self.decode(dataset_raw)
            else:
                phi = self.decode(dataset_raw, N_iter=iter_count)
        correct = 0
        for ks, label in dataset_raw:
            try:
                holds = phi.holds_on(ks)
            except Exception:
                holds = False
            if (holds and label == 1) or (not holds and label == 0):
                correct += 1
        return correct / max(1, len(dataset_raw))


def build_global_ordering(dataset):
    """
    Get global state order and proposition list from given Kripke dataset and (optional) CTL formula.
    dataset: list of tuples (KripkeStructure, label)
    """
    # State order: sort states numerically from first KS if consistent, otherwise union and sorted
    if len(dataset) == 0:
        return [], ["true"]
    all_props = set()
    all_states = set()
    for ks, _ in dataset:
        all_props.update(ks.propositions)
        all_states.update(ks.states)
    all_props.add("true")
    try:
        props_list = sorted(all_props)
    except Exception:
        props_list = list(all_props)
    try:
        states_list = sorted(all_states)
    except Exception:
        states_list = list(all_states)
    return states_list, props_list


# Global writer variable to be accessible at script end
writer = None

def main():
    parser = argparse.ArgumentParser(description="Differentiable CTL Learning")
    parser.add_argument("--data-file", "-f", default=os.path.join("data", "LBT", "f_01-nm_010-sm_005.sp"), help="dataset file path (.sp)")
    parser.add_argument("--n_pos", type=int, default=8, help="max formula length N_F")
    parser.add_argument("--epochs", type=int, default=60, help="training epochs")
    parser.add_argument("--lr", type=float, default=1e-2, help="learning rate")
    parser.add_argument("--device", default="cpu", help="device: cpu | cuda")
    parser.add_argument("--batch-size", type=int, default=1, help="training batch size")
    parser.add_argument("--gamma1", type=float, default=0.3, help="curriculum phase1 fraction (harmonic approx)")
    parser.add_argument("--gamma2", type=float, default=0.3, help="curriculum phase2 fraction (soft-min approx)")
    parser.add_argument("--epsilon", type=float, default=1e-8, help="small epsilon used to stabilize logs/products")
    parser.add_argument("--tau", type=float, default=1e-2, help="tau / temperature for soft-min & product_approx")
    parser.add_argument("--alpha", type=float, default=0.9, help="alpha decay factor for local search")
    parser.add_argument("--n-iter", type=int, default=1000, help="max no-improvement iterations for local search (decode)")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument("--verbose", action="store_true", help="print config and status")
    parser.add_argument("--reg-lambda", type=float, default=1e-2, help="regularization weight")
    parser.add_argument("--logdir", type=str, default=None, help="TensorBoard log dir (e.g., runs/exp1)")
    parser.add_argument("--save-dir", type=str, default=None, help="Checkpoint directory")
    parser.add_argument("--save-every", type=int, default=10, help="Save checkpoint every K epochs")
    parser.add_argument("--theta-forward-constraints", action="store_true", default=False, help="Enable softmax/sigmoid/mask in DiffCTLModel.forward (default: False)")
    parser.add_argument("--log-csv", type=str, default="./log.csv", help="Path to CSV file to append run summary (default: ./log.csv)")
    args = parser.parse_args()
    # 记录脚本开始时间（在解析参数并准备目录后计时更贴近实际运行）
    total_start = time.time()

    # 构造与性能相关超参字符串，以便用于日志/检查点目录命名（包含时间戳）
    perf_parts = [
        f"N{args.n_pos}",
        f"E{args.epochs}",
        f"LR{args.lr}",
        f"BS{args.batch_size}",
        f"G1{args.gamma1}",
        f"G2{args.gamma2}",
        f"EPS{args.epsilon}",
        f"TAU{args.tau}",
        f"A{args.alpha}",
        f"RL{args.reg_lambda}",
        f"S{args.seed}",
        f"TF{int(args.theta_forward_constraints)}"
    ]
    perf_str = "_".join(perf_parts)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    paras_datetime = f"{perf_str}_{timestamp}"

    # 如果 logdir 未传入，则用 runs/{paras_datetime} 作为默认
    if args.logdir is None:
        args.logdir = os.path.join("runs", paras_datetime)
    # 如果 save-dir 未传入，则用 ckpt/{paras_datetime} 作为默认
    if args.save_dir is None:
        args.save_dir = os.path.join("ckpt", paras_datetime)

    # 确保目录存在
    try:
        os.makedirs(args.logdir, exist_ok=True)
        os.makedirs(args.save_dir, exist_ok=True)
    except Exception:
        pass
    # update total_start if earlier steps are lightweight, 保持一致即可（不覆盖）

    filepath = args.data_file
    dataset_raw, ground_phi = read_from_file(filepath)
    if args.verbose:
        print(f"Dataset loaded: {len(dataset_raw)} samples; formula: {ground_phi}")
        print(f"Config: N_F={args.n_pos}, epochs={args.epochs}, lr={args.lr}, device={args.device}, seed={args.seed}, batch_size={args.batch_size}, gamma1={args.gamma1}, gamma2={args.gamma2}, epsilon={args.epsilon}, tau={args.tau}, alpha={args.alpha}, n_iter={args.n_iter}, theta_forward_constraints={args.theta_forward_constraints}")
        print(f"Logdir: {args.logdir}")
        print(f"Save-dir: {args.save_dir}")

    # set random seeds for reproducibility
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda") and torch.cuda.is_available():
        device = torch.device(args.device)
        torch.cuda.manual_seed_all(args.seed)
    else:
        device = torch.device("cpu")

    # build ordering
    states_order, props_list = build_global_ordering(dataset_raw)

    # encode dataset
    dataset_enc = []
    for ks, label in dataset_raw:
        s0, R, L = ks.encode(propositions=props_list, states_order=states_order, dtype=torch.float32)
        dataset_enc.append((s0, R, L, label))

    # Train model
    N_F = args.n_pos
    # create tensorboard writer if requested
    writer = SummaryWriter(args.logdir) if args.logdir else None
    learner = DifferentiableCTLLearner(N_F=N_F, propositions=props_list, device=device, lr=args.lr,
                                       reg_lambda=args.reg_lambda, writer=writer, save_dir=args.save_dir, save_every=args.save_every)
    # set whether forward applies constraints
    learner.theta_forward_constraints = bool(args.theta_forward_constraints)

    # 记录训练时间
    train_start = time.time()
    print("Start training...")
    learner.train(dataset_enc, epochs=args.epochs, batch_size=args.batch_size,
                  gamma1=args.gamma1, gamma2=args.gamma2, eps=args.epsilon, tau=args.tau)
    print("Training finished.")
    train_end = time.time()
    train_time = train_end - train_start
    print(f"Training time: {train_time:.3f} seconds")
    if writer:
        writer.add_scalar("time/training_seconds", train_time, 0)
        writer.add_text("time", f"training_time={train_time:.3f}s")

    # 评估当前参数化模型在训练集上的准确率
    param_acc = learner.evaluate_parametric_accuracy(dataset_enc, batch_size=args.batch_size, tau=args.tau, eps=args.epsilon)
    print(f"Parametric model accuracy on training set: {param_acc:.4f}")

    # 记录解码（搜索）时间
    decode_start = time.time()
    phi_pred = learner.decode(dataset_raw, alpha=args.alpha)
    decode_end = time.time()
    decode_time = decode_end - decode_start
    print(f"Decoding time: {decode_time:.3f} seconds")
    if writer:
        writer.add_scalar("time/decoding_seconds", decode_time, 0)
        writer.add_text("time", f"decoding_time={decode_time:.3f}s")

    print("Decoded formula:", phi_pred)
    print("Decoded formula atomic props:", phi_pred.get_all_atomic_propositions())

    # 评估解码公式在训练集上的准确率
    decoded_acc = learner.evaluate_decoded_accuracy(dataset_raw, phi_pred)
    print(f"Decoded formula accuracy on training set: {decoded_acc:.4f}")

    # 总耗时
    total_end = time.time()
    total_time = total_end - total_start
    print(f"Total runtime: {total_time:.3f} seconds (training: {train_time:.3f}s, decoding: {decode_time:.3f}s)")
    if writer:
        writer.add_scalar("time/total_seconds", total_time, 0)
        writer.add_text("time", f"total_time={total_time:.3f}s; train={train_time:.3f}s; decode={decode_time:.3f}s")

    # Append run summary to CSV (safe, non-blocking on error)
    try:
        csv_path = Path(args.log_csv or "./log.csv")
        # prepare row dict
        row = {
            "timestamp": timestamp,
            "paras_datetime": paras_datetime,
            "data_file": args.data_file,
            "dataset_size": len(dataset_enc),
            "ground_phi": str(ground_phi) if ground_phi is not None else "",
            "n_pos": args.n_pos,
            "epochs": args.epochs,
            "lr": args.lr,
            "device": args.device,
            "batch_size": args.batch_size,
            "gamma1": args.gamma1,
            "gamma2": args.gamma2,
            "epsilon": args.epsilon,
            "tau": args.tau,
            "alpha": args.alpha,
            "n_iter": args.n_iter,
            "seed": args.seed,
            "reg_lambda": args.reg_lambda,
            "theta_forward_constraints": int(args.theta_forward_constraints),
            "train_time_s": f"{train_time:.6f}",
            "decode_time_s": f"{decode_time:.6f}",
            "total_time_s": f"{total_time:.6f}",
            "parametric_acc": f"{param_acc:.6f}",
            "decoded_acc": f"{decoded_acc:.6f}"
        }
        write_header = not csv_path.exists()
        with csv_path.open("a", newline="", encoding="utf-8") as f:
            writer_csv = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer_csv.writeheader()
            writer_csv.writerow(row)
    except Exception:
        # 不要抛出异常影响程序退出
        pass

if __name__ == "__main__":
    main()
    # close writer if used
    if 'writer' in locals() and writer is not None:
        writer.close()