import torch
import torch.nn.functional as F

from vtq.data import batches


@torch.inference_mode()
def predict(fn, images, norm, batch_size=64):
    """Runs `fn` (PyTorch module or TRTModel) over all images, returns float32 logits on CPU."""
    return torch.cat([fn(x).float().cpu() for x in batches(images, batch_size, norm)])


def top1(logits, labels):
    return (logits.argmax(1) == labels).float().mean().item() * 100


def agreement(logits, ref_logits):
    """% of images where the top-1 prediction matches the reference (FP32) model."""
    return (logits.argmax(1) == ref_logits.argmax(1)).float().mean().item() * 100


def kl_to_ref(logits, ref_logits):
    """Mean KL(ref || q) over images. Much less noisy than top-1 on a small subset,
    where a single image flipping moves accuracy by 1/N."""
    return F.kl_div(F.log_softmax(logits, 1), F.log_softmax(ref_logits, 1),
                    log_target=True, reduction="batchmean").item()


def summarize(logits, labels, ref_logits=None):
    out = {"top1": round(top1(logits, labels), 3)}
    if ref_logits is not None:
        out["agree_fp32"] = round(agreement(logits, ref_logits), 3)
        out["kl_fp32"] = kl_to_ref(logits, ref_logits)
    return out
