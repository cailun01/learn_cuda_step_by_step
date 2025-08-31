
#include "register/tilingdata_base.h"

namespace optiling
{
  BEGIN_TILING_DATA_DEF(FuseCrossEntropyLossGradTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, token_num);
  TILING_DATA_FIELD_DEF(uint32_t, vocab_size);
  TILING_DATA_FIELD_DEF(uint32_t, tiling_vocab_size);
  TILING_DATA_FIELD_DEF(uint32_t, tiling_num_vocab);

  TILING_DATA_FIELD_DEF(float, label_smooth);
  TILING_DATA_FIELD_DEF(int, ignore_index);
  TILING_DATA_FIELD_DEF(float, logits_scale);
  TILING_DATA_FIELD_DEF(float, lse_square_scale);
  TILING_DATA_FIELD_DEF(float, smooth_negative);

  END_TILING_DATA_DEF;

  REGISTER_TILING_DATA_CLASS(FuseCrossEntropyLossGrad, FuseCrossEntropyLossGradTilingData)
}
