"""Max-pooling KWS loss (Sun et al. 2016, "Max-pooling loss training of LSTM for keyword spotting").

- positives: only the single best frame inside the positive window has to fire
- negatives: every frame is pushed down, and the loudest frame of each clip gets an extra push,
  which is exactly the frame that would have become a false alarm
"""
import torch
import torch.nn.functional as F


def kws_loss(logits, target, cfg):
    t = target.long()
    neg, pos = t == 0, t == 1
    zero = logits.sum() * 0

    l_frame = (F.softplus(logits) * neg).sum() / neg.sum().clamp(min=1)

    has_neg = neg.any(1)
    neg_max = logits.masked_fill(~neg, -1e4).amax(1)
    l_negmax = F.softplus(neg_max[has_neg]).mean() if has_neg.any() else zero

    has_pos = pos.any(1)
    pos_max = logits.masked_fill(~pos, -1e4).amax(1)
    l_pos = F.softplus(-pos_max[has_pos]).mean() if has_pos.any() else zero

    total = cfg.w_pos * l_pos + cfg.w_negmax * l_negmax + cfg.w_frame * l_frame
    return total, {"pos": l_pos.detach(), "negmax": l_negmax.detach(), "frame": l_frame.detach()}
