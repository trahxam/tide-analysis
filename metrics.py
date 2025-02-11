import torch
import numpy as np

from scipy.optimize import linear_sum_assignment


def get_optimal_matching(costs):
    # Cost matrix indices are batch, pred, true
    # Have to detach and move the tensor from GPU to CPU then convert to numpy so we can use SciPy matcher
    device = costs.device
    costs = costs.detach().cpu().numpy()
    pred_idxs = np.zeros(shape=(costs.shape[0], costs.shape[1]), dtype=int)

    # Do the matching sequentially for each example in the batch
    for k in range(costs.shape[0]):
        true_idx, pred_idx = linear_sum_assignment(costs[k].T)
        # These indicies can be used to permute the predictions so they now match the truth objects
        pred_idxs[k] = pred_idx

    # Convert back into a torch tensor and move it back onto the GPU
    pred_idxs = torch.from_numpy(pred_idxs).long().to(device)
    return pred_idxs


def calc_match_scores(pred_pix_valid, pred_sct_valid, pred_valid, true_pix_valid, true_sct_valid, true_valid, metric):   
    # Masks indicating whether for each track-hit pair we have a true positive, false negative etc. 
    # They will each have shape (batch x num pred tracks x num true tracks) - we sum over the hit dimension
    pix_tp = torch.einsum("bnc,bmc->bnm", pred_pix_valid.float(), true_pix_valid.float())
    pix_fp = torch.einsum("bnc,bmc->bnm", pred_pix_valid.float(), (~true_pix_valid).float())
    pix_fn = torch.einsum("bnc,bmc->bnm", (~pred_pix_valid).float(), true_pix_valid.float())

    sct_tp = torch.einsum("bnc,bmc->bnm", pred_sct_valid.float(), true_sct_valid.float())
    sct_fp = torch.einsum("bnc,bmc->bnm", pred_sct_valid.float(), (~true_sct_valid).float())
    sct_fn = torch.einsum("bnc,bmc->bnm", (~pred_sct_valid).float(), true_sct_valid.float())

    eps = 1e-6

    # Using the masks we calculate the desired score - the eps term prevents any division by zero
    if metric == "tmp":
        score = (2 * pix_tp + sct_tp) / (2 * (pix_tp + pix_fp)+ sct_tp + sct_fp  + eps)
    elif metric == "iou":
        score = (2 * pix_tp + sct_tp) / (2 * (pix_tp + pix_fp + pix_fn) + sct_tp + sct_fp + sct_fn + eps)
    elif metric == "dice":
        score = 2 * (pix_tp + sct_tp) / ( 2 * pix_tp + pix_fp + pix_fn + 2 * sct_tp + sct_fp + sct_fn + eps)
    else:
        raise ValueError(f"Unknown score metrc: {metric}")

    # The score between a track slot that we preidcted to be empty and any true slots should be zero
    score = score * pred_valid[:,:,None].float()
    # The score between all of the predicted track slots and any truly empty slot should be zero
    score = score * true_valid[:,None,:].float()

    return score
