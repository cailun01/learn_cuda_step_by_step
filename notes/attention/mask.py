import torch

"""
torch.tril(input, diagonal=0, *, out=None) → Tensor
Returns the lower triangular part of the matrix (2-D tensor) or batch of matrices input, the other elements of the result tensor out are set to 0.

The lower triangular part of the matrix is defined as the elements on and below the diagonal.

The argument diagonal controls which diagonal to consider. If diagonal = 0, all elements on and below the main diagonal are retained. A positive value includes just as many diagonals above the main diagonal, and similarly a negative value excludes just as many diagonals below the main diagonal.

"""

def create_causal_mask(seq_len: int, device: torch.device ="cpu", dtype=torch.float32):
    mask = torch.full((seq_len, seq_len), torch.finfo(dtype).min, device=device, dtype=dtype)
    mask = torch.triu(mask, diagonal=1)
    return mask


def sliding_window_causal_mask(seq_len: int, device: torch.device ="cpu", dtype=torch.float32, sliding_window: int = 4096):
    """
    Creates a causal mask with a sliding window.

    This function first creates a boolean tensor where `True` values represent
    positions that are allowed to be attended to.
    - `torch.tril` ensures causality (no attending to the future).
    - `torch.triu` creates the sliding window effect by masking out tokens
      that are too far in the past.
    Finally, it converts this boolean mask to an additive mask for attention mechanisms
    by setting masked positions to negative infinity.
    """
    # Create a tensor of ones.
    tensor = torch.ones(seq_len, seq_len, device=device, dtype=dtype)

    # Apply causal mask (lower triangular part).
    causal_mask = torch.tril(tensor, diagonal=0)

    # Apply sliding window by masking out elements that are too far in the past.
    # This keeps a "band" of ones.
    window_mask = torch.triu(causal_mask, diagonal=-sliding_window + 1)

    # Convert the 1s/0s mask to a 0/-inf mask for attention scores.
    # `torch.log(1)` is 0, and `torch.log(0)` is -inf.
    mask = torch.log(window_mask)

    return mask


if __name__ == "__main__":
    mask = create_causal_mask(5)
    print(mask)

    sliding_mask = sliding_window_causal_mask(5, sliding_window=3)
    print(sliding_mask)