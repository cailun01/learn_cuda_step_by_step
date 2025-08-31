import torch
import torch.nn as nn

from mindspeed_op_builder import FuseCrossEntropyLossOpBuilder

fuse_cross_entropy_loss_ops = FuseCrossEntropyLossOpBuilder().load()


def npu_fuse_cross_entropy_loss(
    logits: torch.Tensor,
    label: torch.Tensor,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    logits_scale: float = 1.0,
    lse_square_scale: float = 0.0,
    inplace_backward: bool = False,
):
    return fuse_cross_entropy_loss_ops.npu_fuse_cross_entropy_loss(
        logits, label, ignore_index, label_smoothing, logits_scale,
        lse_square_scale, inplace_backward)


class NPUFuseCrossEntropyLoss(nn.Module):

    def __init__(
        self,
        ignore_index=-100,
        reduction="mean",
        label_smoothing=0.0,
        logits_scale=1.0,
        lse_square_scale=0.0,
        return_z_loss=False,
        inplace_backward=False,
    ):
        """
        Arguments:
            ignore_index: int. If labels = ignore_index, the loss is set to 0.0.
            label_smoothing: float
            lse_square_scale: float. If > 0, we add lse_square_scale * lse(logits) ^ 2 to the loss.
            This is also referred to as "z-loss".
            return_z_loss: bool. If True, we return the component of the loss contributed by
            the lse_square_scale value. This value is only for logging and does not support
            backprop.
        """
        super().__init__()
        if reduction not in ["mean", "none", "sum"]:
            raise NotImplementedError(
                "Only support reduction = 'mean' or 'none' or 'sum'"
            )
        self.ignore_index = ignore_index
        self.reduction = reduction
        self.label_smoothing = label_smoothing
        self.logits_scale = logits_scale
        self.lse_square_scale = lse_square_scale
        self.return_z_loss = return_z_loss
        self.inplace_backward = inplace_backward

    def forward(self, logits, label):
        """
        Arguments:
            logits: (batch, vocab_size)
            label: (batch,)
        Returns:
            loss: (batch,) if reduction is 'none', else (), dtype float
            z_loss: (batch,) if reduction is 'none', else (), dtype float (if self.return_z_loss)
        """
        loss, z_loss = npu_fuse_cross_entropy_loss(
            logits,
            label.to(torch.int32),
            label_smoothing=self.label_smoothing,
            logits_scale=self.logits_scale,
            lse_square_scale=self.lse_square_scale,
            ignore_index=self.ignore_index,
            inplace_backward=self.inplace_backward,)
        if self.reduction == "mean":
            # 防止溢出
            loss = loss / (label != self.ignore_index).sum()
            loss = loss.sum()
        elif self.reduction == "sum":
            loss = loss.sum()
        else:
            loss = loss

        if not self.return_z_loss:
            return loss.to(logits.dtype)

        if self.reduction == "mean":
            z_loss = z_loss / (label != self.ignore_index).sum()
            z_loss = z_loss.sum()
        elif self.reduction == "sum":
            z_loss = z_loss.sum()
        else:
            z_loss = z_loss

        return loss, z_loss
