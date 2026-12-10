import torch
import torch.nn.functional as f 



def classification_loss(y_true, y_pred_logits):
    """
    Binary cross-entropy loss for binary classification.

    Args:
        y_true:        (N,) binary labels (0 or 1)
        y_pred_logits: (N,) raw logits (before sigmoid) — matches model's single output
    """
    return f.binary_cross_entropy_with_logits(
        y_pred_logits.view(-1),
        y_true.float().view(-1)
    )



def cox_loss(y_time, y_event, y_pred, eps=1e-8):
    """
    Efficient Cox negative partial log-likelihood (O(N) time, no NxN mask).

    Args:
        y_time: (N,) event/censoring times
        y_event: (N,) event indicators (1=event, 0=censored)
        y_pred: (N,) predicted log-risk scores
        eps: small number for numerical stability

    Returns:
        Scalar tensor: mean negative log partial likelihood
    """
    # ---- Sort by descending time ----
    order = torch.argsort(-y_time)  # largest time first
    y_time = y_time[order]
    y_event = y_event[order]
    y_pred = y_pred[order]

    # ---- Log cumulative sum of exponentiated predictions ----
    # log(sum_{j >= i} exp(y_pred_j))
    log_cumsum_exp = torch.logcumsumexp(y_pred, dim=0)

    # ---- Negative partial log-likelihood ----
    # Only include uncensored events (y_event == 1)
    cox = -torch.sum((y_pred - log_cumsum_exp) * y_event) / y_event.sum().clamp_min(1.0)    # if no event, div by 1 (no normalization)

    return cox


def survcon_loss(
    f_rna: torch.Tensor,
    f_wsi: torch.Tensor,
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    margin: float = 0.5,
    lambda_cos: float = 1.0,
    eps: float = 1e-8,
    device: torch.device = torch.device("cuda")):
    """
    Computes: loss = Cox negative partial log-likelihood + lambda_cos * cosine contrastive hinge loss.

    Args:
        f_rna, f_wsi: (N, D) float tensors (encoders output features)
        y_true: (N,2) (times, events) tensor
        y_pred: (N,) model outputs 
        margin: hinge margin for the cosine term
        lambda_cos: weight on the cosine term
        eps: numerical stability constant

    Returns:
        total_loss, dict with components {"cox": ..., "cosine": ...}
    """
    # Ensure shapes/devices/dtypes
    f_rna  = f_rna.to(device).float()
    f_wsi  = f_wsi.to(device).float()
    y_true = y_true.to(device).float()
    y_pred = y_pred.to(device).view(-1).float()

    # ----- Cosine contrastive hinge loss -----
    # positive: same index; negative: permuted index
    with torch.no_grad():
        j = torch.randperm(f_wsi.size(0), device=device)
    
    # normalize safely
    n_rna = f_rna.norm(dim=1).clamp_min(eps)
    n_wsi = f_wsi.norm(dim=1).clamp_min(eps)
    n_wsi_j = f_wsi[j].norm(dim=1).clamp_min(eps)

    same_sim = (f_rna * f_wsi).sum(dim=1) / (n_rna * n_wsi)              # cos(pos)
    diff_sim = (f_rna * f_wsi[j]).sum(dim=1) / (n_rna * n_wsi_j)         # cos(neg)

    cosine_hinge = torch.clamp_min(margin - (same_sim - diff_sim), 0.0).mean()

    # ----- Cox partial log-likelihood -----
    # events = y_true[:,1]  # 1 if event occurred, 0 if censored
    # y_pred_exp = torch.exp(y_pred)  # (N,)

    # # R[i, j] = 1 if y_j >= y_i (j is in the risk set of i)
    # R_mask = y_true[:,0].view(-1, 1) <= y_true[:,0].view(1, -1)  # (N, N)
    # # sum over risk set for each i
    # exp_risks = (y_pred_exp.view(1,-1) * R_mask).sum(dim=1).clamp_min(eps)  # (N,)
    # log_risk = torch.log(exp_risks)

    # negative partial log-likelihood (mean over batch, weighted by y_event so only events contribute to loss)
    #cox_loss = -((y_pred - log_risk) * events).mean()           # mean over batch
    # cox_loss = -((y_pred - log_risk) * events) / events.sum()   # mean over events

    # ----- Cox partial log-likelihood (efficient version) -----
    cox_term = cox_loss(y_true[:,0], y_true[:,1], y_pred, eps=eps)

    # ----- Total -----
    total = cox_term + lambda_cos * cosine_hinge

    return total, {"cox": cox_term.detach(), "cosine": cosine_hinge.detach()}
