#include "kernel_operator.h"
#include <cmath>
using namespace Ascend;

constexpr uint32_t BUFFER_NUM = 2;

class KernelFuseCrossEntropyLossGrad {
public:
    __aicore__ inline KernelFuseCrossEntropyLossGrad() {}

    __aicore__ inline void Init(GM_AODOR logits, GM_AODOR labels, GM_AODOR loss, GM_AODOR z_loss, GM_AODOR logits_grad, GM_AODOR tiling) {
        ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");

        GET_TILING_DATA(tiling_data, tiling);

        this->label_smooth = tiling_data.label_smooth;
        this->ignore_index = tiling_data.ignore_index;
        this->logits_scale = tiling_data.logits_scale;
        this->lse_square_scale = tiling_data.lse_square_scale;
        this->smooth_negative = tiling_data.smooth_negative;

        this->use_label_smooth = tiling_data.label_smooth != 0.0f;
        this->use_logits_scale = tiling_data.logits_scale != 1.0f;
        this->use_lse_square_scale = tiling_data.lse_square_scale != 0.0f;

        this->token_num = tiling_data.token_num;
        this->vocab_size = tiling_data.vocab_size;
        this->tiling_vocab_size = tiling_data.tiling_vocab_size;
        this->tiling_num_vocab = tiling_data.tiling_num_vocab;

        this->each_block_token_num = this->token_num / GetBlockNum();
        this->token_idx = this->each_block_token_num * GetBlockIdx();

        // 尾数处理
        if (this->token_num % GetBlockNum() != 0) {
            this->each_block_token_num += 1;
            this->token_idx += GetBlockIdx();
        } else {
            this->token_idx = GetBlockIdx();
        }

        this->token_idx += this->token_num % GetBlockNum();

        // prepare global address
        logitsGM.SetGlobalBuffer((GM_DTYPE_LOGITS * )logits + this->token_idx * this->vocab_size, this->each_block_token_num * this->vocab_size);
        labelsGM.SetGlobalBuffer((GM_DTYPE_LABELS * )labels + this->token_idx, this->each_block_token_num);
        lossGM.SetGlobalBuffer((GM_DTYPE_LSE * )loss + this->token_idx, this->each_block_token_num);
        zLossGradGM.SetGlobalBuffer((GM_DTYPE_LSE * )z_loss_grad + this->token_idx, this->each_block_token_num);
        logitsGradGM.SetGlobalBuffer((GM_DTYPE_LOGITS_GRAD * )logits_grad + this->token_idx * this->vocab_size, this->each_block_token_num * this->vocab_size);

        // queue
        pipe.InitBuffer(inQueLogits, BUFFER_NUM, this->tiling_vocab_size * sizeof(DTYPE_LOGITS));
        pipe.InitBuffer(inQueLabels, BUFFER_NUM, sizeof(DTYPE_LABELS));
        pipe.InitBuffer(inQueLse, BUFFER_NUM, sizeof(DTYPE_LSE));
        pipe.InitBuffer(inQueLseGrad, BUFFER_NUM, sizeof(DTYPE_LSE_GRAD));
        pipe.InitBuffer(outqueLogitsGrad, BUFFER_NUM, this->tiling_vocab_size * sizeof(DTYPE_LOGITS_GRAD));
        if constexpr (std::is_same<DTYPE_LOGITS, float>::value || std::is_same<DTYPE_LOGITS, float16>::value) {
        pipe.InitBuffer(castLogitsBuf, this->tiling_vocab_size * sizeof(float));
        pipe.InitBuffer(castLogitsGradBuf, this->tiling_vocab_size * sizeof(float));
    }
    

    __aicore__ inline void Process() {
        if (GetBlockIdx() == GetBlockNum()) {
            return;
        }

        for (int token_idx = 0; token_idx < this->each_block_token_num; ++token_idx) {
            CopyInForToken(token_idx);

            LocalTensor<DTYPE_LABELS> labelLocal = inQueLabels.DeQue<DTYPE_LABELS>();
            LocalTensor<DTYPE_LSE> lseLocal = inQueLse.DeQue<DTYPE_LSE>();
            LocalTensor<DTYPE_LSE_GRAD> lossGradLocal = inQueLseGrad.DeQue<DTYPE_LSE_GRAD>();

            uint64_t label_idx = static_cast<uint64_t>(labelsLocal.GetValue(0));
            float lse_val = static_cast<float>(lseLocal.GetValue(0));
            float loss_grad_val = static_cast<float>(loss_gradLocal.GetValue(0));
            

            if (this->use_logits_scale) {
                loss_grad_val *= this->logits_scale;
            }
                if (label_idx == this->ignore_index) {
                    loss_grad_val = 0.0f;
                }

                uint64_t tiling_label_idx = static_cast<uint64_t>(label_idx / this->tiling_vocab_size);
                uint64_t tiling_label_offset = static_cast<uint64_t>(label_idx % this->tiling_vocab_size);

                for (uint32_t tiling_idx = 0; tiling_idx < this->tiling_num_vocab; ++tiling_idx) {
                    uint32_t curr_vocab_size = this->vocab_size - tiling_idx * this->tiling_vocab_size;
                    if (curr_vocab_size > this->tiling_vocab_size) {
                        curr_vocab_size = this->tiling_vocab_size;
                    }

                    CopyInForTiling(token_idx, tiling_idx, curr_vocab_size);
                    ComputeForTiling(tiling_idx, tiling_label_idx, tiling_label_offset, lse_val, loss_grad_val, curr_vocab_size);
                    CopyOutForTiling(token_idx, tiling_idx, curr_vocab_size);
                }
            }
            inQueLabels.FreeTensor(labelLocal);
            inQueLse.FreeTensor(lseLocal);
            inQueLseGrad.FreeTensor(lossGradLocal);
        }
    }

private:
    // move data from global memory to UB
    __aicore__ inline void CopyInForToken(uint32_t token_idx) {
        // label related
        LocalTensor<DTYPE_LABELS> labelsLocal = inQueLabels.AllocTensor<DTYPE_LABELS>();
        DataCopyExtParams labelCopyParams = {1 * sizeof(DTYPE_LABELS), 0, 0};
        DataCopyPad(labelsLocal.GetData(), labelCopyParams);
        DataCopyPad(labelsLocal.GetData(), labelCopyParams);

        // lse related
        LocalTensor<DTYPE_LSE> lseLocal = inQueLse.AllocTensor<DTYPE_LSE>();
        DataCopyExtParams lseCopyParams = {1 * sizeof(DTYPE_LSE), 0, 0};
        DataCopyPad(lseLocal.GetData(), lseCopyParams);

        // loss grad related
        LocalTensor<DTYPE_LOSS_GRAD> lossGradLocal = inQueLseGrad.AllocTensor<DTYPE_LOSS_GRAD>();
        DataCopyExtParams lossGradParams = {1 * sizeof(DTYPE_LOSS_GRAD), 0, 0};
        DataCopyPad(lossGradLocal.GetData(), lossGradParams);

        inQueLabels.EnQue(labelsLocal);
        inQueLse.EnQue(lseLocal);
        inQueLseGrad.EnQue(lossGradLocal);
    }

    __aicore__ inline void CopyInForTiling(uint32_t token_idx, uint32_t tiling_idx, uint32_t curr_vocab_size) {
        // logits related
        LocalTensor<DTYPE_LOGITS> logitsLocal = inQueLogits.AllocTensor<DTYPE_LOGITS>();
        DataCopyExtParams logitsCopyParams = {curr_vocab_size * sizeof(DTYPE_LOGITS), 0, 0};
        DataCopyPad(logitsLocal.GetData(), logitsCopyParams);
        DataCopyPad(logitsLocal.GetData(), logitsCopyParams);

        logitsLocal.SetGlobalBuffer(logitsGM.GetData() + token_idx * this->vocab_size + tiling_idx * this->tiling_vocab_size, curr_vocab_size);
        logitsCopyParams.dst = logitsLocal.GetData();
        inQueLogits.EnQue(logitsLocal);
    }

    __aicore__ inline void ComputeForTiling(uint32_t tiling_idx, uint64_t tiling_label_idx, uint64_t tiling_label_offset, float lse_val, float loss_grad_val, uint32_t curr_vocab_size) {
        // prepare input
        LocalTensor<DTYPE_LOGITS> logitsLocal = inQueLogits.DeQue<DTYPE_LOGITS>();
        LocalTensor<DTYPE_LOGITS_GRAD> logitsGradLocal = outqueLogitsGrad.AllocTensor<DTYPE_LOGITS_GRAD>();

        if constexpr (std::is_same<DTYPE_LOGITS, float>::value || std::is_same<DTYPE_LOGITS, float16>::value) {
            LocalTensor<float> castLogitsLocal = castLogitsBuf.Get<float>();
            Cast(logitsLocal, castLogitsLocal, ROUNDMODE_CAST_NONE, curr_vocab_size);
        Cast(logitsLocal, logitsGradLocal, ROUNDMODE_CAST_NONE, curr_vocab_size);
        Compute(logitsLocal, tiling_idx, tiling_label_idx, tiling_label_offset, lse_val, loss_grad_val, logitsGradLocal);
        } else {
        ComputeLogitsGrad(logitsLocal, tiling_idx, tiling_label_idx, tiling_label_offset, lse_val, loss_grad_val);
    }
    inQueLogits.FreeTensor(logitsLocal);
    outqueLogitsGrad.EnQue(logitsGradLocal);
    }


    __aicore__ inline void CopyOutForTiling(uint32_t token_idx, uint32_t tiling_idx, uint32_t curr_vocab_size) {
        LocalTensor<DTYPE_LOGITS_GRAD> logitsGradLocal = outqueLogitsGrad.DeQue<DTYPE_LOGITS_GRAD>();
        DataCopyExtParams logitsGradCopyParams = {curr_vocab_size * sizeof(DTYPE_LOGITS_GRAD), 0, 0};
        DataCopyPad(logitsGradLocal.GetData(), logitsGradCopyParams);
        DataCopyPad(logitsGradLocal.GetData(), logitsGradCopyParams);

        logitsGradLocal.SetGlobalBuffer(logitsGradGM.GetData() + token_idx * this->vocab_size + tiling_idx * this->tiling_vocab_size, curr_vocab_size);
        logitsGradCopyParams.dst = logitsGradLocal.GetData();
        outqueLogitsGrad.FreeTensor(logitsGradLocal);
    }

    template <typename type>
    __aicore__ inline void ComputeLogitsGrad(const LocalTensor<type> &logitsLocal, uint32_t tiling_idx, uint64_t tiling_label_idx, uint64_t tiling_label_offset, float lse_val, float loss_grad_val) 
    {
        LocalTensor<type> logitsGradTensor = logitsGradBuf.Get<type>();
        float d_label_smooth = 1.0f;
        if (this->use_label_smooth) {
            d_label_smooth = this->label_smooth;
            TEventID eventID = TV5::GetPipePri()::FetchEventID(HardEvent::V5_0);
            SetFlag(HardEvent::V5_0, eventID);
            WaitFlag(HardEvent::V5_0, eventID);
            logitsGradTensor.SetValue(tiling_label_offset, logitsGradTensor.GetValue(tiling_label_offset) - d_label_smooth);
            if (this->use_label_smooth) {
                Adds(logitsGradTensor, logitsGradTensor, this->smooth_negative, curr_vocab_size);
            }
        }
        Adds(logitsGradTensor, logitsGradTensor, this->smooth_negative, curr_vocab_size);
        Muls(logitsGradTensor, logitsGradTensor, loss_grad, curr_vocab_size);
        Exp(logitsGradTensor, logitsGradTensor, curr_vocab_size);
        Adds(logitsGradTensor, logitsGradTensor, static_cast<type>(-1.0f * lse), curr_vocab_size);
    }

private:
    TPipe pipe;

    // queues
    TQueue<DTYPE_LOGITS, VECCIN, BUFFER_NUM> inQueLogits;
    TQueue<DTYPE_LABELS, VECCIN, BUFFER_NUM> inQueLabels;
    TQueue<DTYPE_LSE, VECCIN, BUFFER_NUM> inQueLse;
    TQueue<DTYPE_LSE_GRAD, VECCIN, BUFFER_NUM> inQueLseGrad;
    TQueue<DTYPE_LOGITS_GRAD, VECOUT, BUFFER_NUM> outqueLogitsGrad;

    // buffers
    TBuf<DTYPE_LOGITS, TPPosition::VECCIN> castLogitsBuf;
    TBuf<DTYPE_LOGITS_GRAD, TPPosition::VECCIN> castLogitsGradBuf;

    // global tensors
    GlobalTensor<DTYPE_LOGITS> logitsGM;
    GlobalTensor<DTYPE_LABELS> labelsGM;
    GlobalTensor<DTYPE_LSE> lossGM;
    GlobalTensor<DTYPE_LSE_GRAD> zLossGradGM;
    GlobalTensor<DTYPE_LOGITS_GRAD> logitsGradGM;

    uint32_t token_num, vocab_size;
    uint32_t tiling_idx, token_idx;
    uint32_t each_block_token_num;
    uint32_t tiling_vocab_size;
    uint32_t tiling_num_vocab;

    // attr
    int ignore_index;
    float label_smooth, logits_scale, lse_square_scale;
    bool use_label_smooth, use_logits_scale, use_lse_square_scale;
    float smooth_negative;
};



extern "C" __global__ __aicore__ void fuse_cross_entropy_loss_grad(GM_AODOR logits, GM_AODOR labels, GM_AODOR loss, GM_AODOR z_loss, GM_AODOR logits_grad) {
    KernelFuseCrossEntropyLossGrad op;
    op.Init(logits, labels, loss, z_loss, logits_grad);
    op.Process();
}