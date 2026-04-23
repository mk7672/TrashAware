import torch
import torch.nn.functional as F

def detection_loss(pred, target):
    obj = target[..., 4]
    noobj = 1 - obj

    # === XY LOSS ===
    xy_loss = ((pred[..., :2] - target[..., :2])**2 * obj[..., None]).sum()

    # === WH LOSS (sqrt stabilizes large boxes) ===
    wh_loss = ((torch.sqrt(pred[..., 2:4] + 1e-6) - 
                torch.sqrt(target[..., 2:4] + 1e-6))**2 * obj[..., None]).sum()

    # === CONFIDENCE LOSS (BCE) ===
    conf_loss = F.binary_cross_entropy(pred[..., 4], target[..., 4], reduction='none')
    conf_loss = (conf_loss * (obj * 5 + noobj * 0.5)).sum()

    # === CLASS LOSS ===
    cls_pred = pred[..., 5:]
    cls_target = target[..., 5:].argmax(dim=-1)

    cls_loss = F.cross_entropy(
        cls_pred.reshape(-1, cls_pred.shape[-1]),   # ✅ FIX
        cls_target.reshape(-1),
        reduction='none'
    )

    cls_loss = (cls_loss * obj.reshape(-1)).sum()

    total = xy_loss + wh_loss + conf_loss + cls_loss
    return total / (obj.sum() + 1e-6)