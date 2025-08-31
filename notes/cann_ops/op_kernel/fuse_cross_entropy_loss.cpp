#include "kernel_operator.h"
using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;

class KernelFuseCrossEntropyLoss
{
public:
    __aicore__ inline KernelFuseCrossEntropyLoss() {}

    __aicore__ inline void Init(
        GM_ADDR logits, GM_ADDR labels, GM_ADDR loss, GM_ADDR z_loss, GM_ADDR tiling) {
        GET_TILING_DATA(tiling_data, tiling);
        ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");

        this->label_smooth = tiling_data.label_smooth;
        this->ignore_index = tiling_data.ignore_index;
        this->logits_scale = tiling_data.logits_scale;
        this->lse_square_scale = tiling_data.lse_square_scale;
        this->use_label_smooth = tiling_data.label_smooth != 0.0f;
        this->use_logits_scale = tiling_data.logits_scale != 1.0f;
        this->use_lse_square_scale = tiling_data.lse_square_scale != 0.0f;

        this->token_num = tiling_data.token_num;
        this->vocab_size = tiling_data.vocab_size;

        this->tiling_vocab_size = tiling_data.tiling_vocab_size;
        
        this->tiling_num_vocab = tiling_data.tiling_num_vocab;

        // TODO
        // this->tiling_token_num = this->token_num / GetBlockNum();
        
        this->each_block_token_num = this->token_num / GetBlockNum();
        this->token_idx = this->each_block_token_num * GetBlockIdx();        
        // 尾数处理
        if (this->token_num % GetBlockNum() != 0 && GetBlockIdx() != 0)
        {
            this->each_block_token_num += 1;
            this->token_idx += GetBlockIdx();
        }
        else 
        {
            this->token_idx = this->token_num % GetBlockNum();
        }

        logitsGm.SetGlobalBuffer((__gm__ DTYPE_LOGITS *)logits + this->token_idx * this->vocab_size, this->each_block_token_num * this->vocab_size);
        labelsGm.SetGlobalBuffer((__gm__ DTYPE_LABELS *)labels + this->token_idx, this->each_block_token_num);

        lseGM.SetGlobalBuffer((__gm__ DTYPE_LSE *)loss + this->token_idx, this->each_block_token_num);
        zLossGM.SetGlobalBuffer((__gm__ DTYPE_LSE *)z_loss + this->token_idx, this->each_block_token_num);
        logitsGm.SetGlobalBuffer((__gm__ DTYPE_LSE *)logits + this->token_idx * this->vocab_size, this->vocab_size);

        pipe.InitBuffer(logitsQueLabels, BUFFER_NUM, this->tiling_vocab_size * sizeof(DTYPE_LOGITS));
        pipe.InitBuffer(lossQueLabels, BUFFER_NUM, sizeof(DTYPE_LABELS));
        if constexpr (std::is_same<DTYPE_LOGITS, bfloat16_t>::value || std::is_same<DTYPE_LOGITS, float16_t>::value) 
        {
            pipe.InitBuffer(castLogitsBuf, this->tiling_vocab_size * sizeof(float));
        }
        pipe.InitBuffer(outQueueLse, BUFFER_NUM, sizeof(DTYPE_LSE) * this->tiling_num_vocab);
        pipe.InitBuffer(outQueueLoss, BUFFER_NUM, sizeof(DTYPE_LSE));
        pipe.InitBuffer(outQueueZLoss, BUFFER_NUM, sizeof(DTYPE_LSE));
        pipe.InitBuffer(calcBuf, this->tiling_vocab_size * sizeof(DTYPE_LSE));
        pipe.InitBuffer(maxBuf, sizeof(DTYPE_LSE) * this->tiling_num_vocab);
        pipe.InitBuffer(globalMaxBuf, sizeof(DTYPE_LSE));
    }

    __aicore__ inline void Process()
    {
        if (GetBlockIdx() >= GetBlockNum())
        {
            return;
        }
        int loopCount = this->each_block_token_num;
        for (int token_idx = 0; token_idx < loopCount; ++token_idx) 
        {
            CopyInLabel(token_idx);
            LocalTensor<DTYPE_LABELS> labelsLocal = inQueueLabel.DeQue<DTYPE_LABELS>();
            auto label_idx = labelsLocal.GetValue(0);
            inQueueLabel.FreeTensor(labelsLocal);

            LocalTensor<DTYPE_LSE> lseLocal = outQueueLse.AllocTensor<DTYPE_LSE>();
            LocalTensor<DTYPE_LSE> lossLocal = outQueueLoss.AllocTensor<DTYPE_LSE>();
            LocalTensor<DTYPE_LSE> zlossLocal = outQueueZLoss.AllocTensor<DTYPE_LSE>();
            LocalTensor<DTYPE_LSE> maxLocal = maxBuf.Get<DTYPE_LSE>();
            lossLocal.SetValue(0, static_cast<DTYPE_LSE>(0.0));
            zlossLocal.SetValue(0, static_cast<DTYPE_LSE>(0.0));
            
            for (int tiling_idx = 0; tiling_idx < this->tiling_num_vocab; ++tiling_idx) 
            {
                this->curr_vocab_size = this->vocab_size - tiling_idx * this->tiling_vocab_size;
                if (this->curr_vocab_size > this->tiling_vocab_size) 
                {
                    this->curr_vocab_size = this->tiling_vocab_size;
                }
                CopyInTilingLogits(token_idx, tiling_idx);
                int32_t tiling_label_idx = -1;
                if (label_idx == this->ignore_index) 
                {
                    tiling_label_idx = -2;
                } 
                else if (label_idx / this->tiling_vocab_size == tiling_idx) 
                {
                    tiling_label_idx = label_idx % this->tiling_vocab_size;
                }
                ComputeTilingLse(tiling_label_idx, lseLocal[tiling_idx], maxLocal[tiling_idx], lossLocal);
            }
            Log(lseLocal, lseLocal, this->tiling_num_vocab);
            Add(lseLocal, lseLocal, maxLocal, this->tiling_num_vocab);
            if (this->tiling_num_vocab > 1) 
            {
                CombineLse(lseLocal, maxLocal);
            }
            if (label_idx != this->ignore_index) 
            {
                ComputeLoss(label_idx, lossLocal, zlossLocal);
            }

            outQueueLse.EnQue(lseLocal);
            outQueueLoss.EnQue(lossLocal);
            outQueueZLoss.EnQue(zlossLocal);
            CopyOut(token_idx);
        }
    }

private:
    __aicore__ inline void CopyInTilingLogits(int32_t token_idx, int32_t tiling_idx) 
    {
        LocalTensor<DTYPE_LOGITS> logitsLocal = inQueueLogits.AllocTensor<DTYPE_LOGITS>();
        // 32B对齐内存对齐
        DataCopyExtParams logitscopyParams{1, static_cast<uint32_t>(this->curr_vocab_size * sizeof(DTYPE_LOGITS)), 0, 0, 0};
        DataCopyExtParams<DTYPE_LOGITS> logitspadParams;
        DataCopyPad(logitsLocal,
            logitsGm[token_idx * this->vocab_size + tiling_idx * this->tiling_vocab_size], logitscopyParams, logitspadParams);
        inQueueLogits.EnQue(logitsLocal);
    }

    __aicore__ inline void ComputeTilingLse(
        int32_t label_idx, const LocalTensor<DTYPE_LSE> &lseLocal,
        const LocalTensor<DTYPE_LSE> &maxLocal, const LocalTensor<DTYPE_LSE> &lossLocal) 
    {
        LocalTensor<DTYPE_LOGITS> logitsLocal = inQueueLogits.DeQue<DTYPE_LOGITS>();
        if constexpr (std::is_same<DTYPE_LOGITS, float32>::value) 
        {
            // compute_lse
            ComputeLse(label_idx, logitsLocal, lseLocal, maxLocal, lossLocal);
        }
        else 
        {
            // 转成float32计算的原因：防止fp16 reducesum的时候溢出，vector算子不支持fp16
            LocalTensor<float> castLogitsTensor = castLogitsBuf.Get<float>();
            Cast(castLogitsTensor, logitsLocal, RoundMode::CAST_NONE, this->curr_vocab_size);
            ComputeLse(label_idx, castLogitsTensor, lseLocal, maxLocal, lossLocal);  
        }
        inQueueLogits.FreeTensor(logitsLocal);
    }

    template <typename type>
    __aicore__ inline void ComputeLse(int32_t label_idx, const LocalTensor<type> &logitsLocal, 
        const LocalTensor<DTYPE_LSE> &lseLocal, const LocalTensor<DTYPE_LSE> &maxLocal, const LocalTensor<DTYPE_LSE> &lossLocal) 
    {
        LocalTensor<typeT> workLocal = calcBuf.Get<typeT>();
        if (this->use_logits_scale) 
        {
            Muls(logitsLocal, logitsLocal, static_cast<typeT>(this->logits_scale), this->curr_vocab_size);
        }
        if (label_idx != -2) 
        {
            if (this->use_label_smooth)
            {

                ReduceSum(workLocal, logitsLocal, this->curr_vocab_size);
                float smooth_label = float(workLocal.GetValue(0)) / this->vocab_size * this->label_smooth;
                if (label_idx != -1) 
                {
                    smooth_label += (1 - this->label_smooth) * float(logitsLocal.GetValue(label_idx));   
                }
                Adds(lossLocal, lossLocal, static_cast<DTYPE_LSE>(smooth_label), 1);
            }
            else if (label_idx == -1) 
            {
                TEventID eventIdVToS = GetTPipePtr()->FetchEventID(HardEvent::V_S);
                SetFlag(HardEvent::V_S, eventIdVToS);
                WaitFlag(HardEvent::V_S, eventIdVToS);
                lossLocal.SetValue(0, logitsLocal.GetValue(label_idx));
            }
        }

        // reduce_max
        ReduceMax(maxLocal, logitsLocal, workLocal, this->curr_vocab_size, false);
        // Exp
        Adds(logitsLocal, logitsLocal, static_cast<typeT>(-float(maxLocal.GetValue(0))), this->curr_vocab_size);
        Exp(logitsLocal, logitsLocal, this->curr_vocab_size);
        //reduce_sum
        ReduceSum(lseLocal, logitsLocal, workLocal, this->curr_vocab_size);
    }

    __aicore__ inline void CombineLse(const LocalTensor<DTYPE_LSE> &lseLocal, const LocalTensor<DTYPE_LSE> &maxLocal) 
    {
        Exp(lseLocal, lseLocal, this->tiling_num_vocab);
        LocalTensor<DTYPE_LSE> workLocal = calcBuf.Get<DTYPE_LSE>();
        ReduceSum(lseLocal, lseLocal, this->tiling_num_vocab);
        Log(lseLocal, lseLocal, this->tiling_num_vocab);
    }

    __aicore__ inline void CopyInLabel(int32_t token_idx)
    {
        LocalTensor<DTYPE_LABELS> labelsLocal = inQueueLabel.AllocTensor<DTYPE_LABELS>();
        DataCopyExtParams labelCopyParams{1, 1 * sizeof(DTYPE_LABELS), 0, 0, 0};
        DataCopyPadExtParams<DTYPE_LABELS> labelpadParams;
        DataCopyPad(labelsLocal, labelsGm[token_idx], labelCopyParams, labelpadParams);
        inQueueLabel.EnQue(labelsLocal);
    }

    __aicore__ inline void ComputeLoss(const LocalTensor<DTYPE_LSE> &lseLocal, 
    const LocalTensor<DTYPE_LSE> &lossLocal, const LocalTensor<DTYPE_LSE> &zlossLocal) 
    {
        Sub(lossLocal, lseLocal, lossLocal, 1);
        if (this->use_lse_square_scale)
        {
            Mul(zlossLocal, lseLocal, lseLocal, 1);
            Muls(zlossLocal, zlossLocal, static_cast<DTYPE_LSE>(this->lse_square_scale), 1);
            Add(lossLocal, zlossLocal, lossLocal, 1);
        }
    }

    __aicore__ inline void CopyOut(int32_t token_idx) 
    {
        LocalTensor<DTYPE_LSE> lseLocal = outQueueLse.DeQue<DTYPE_LSE>();
        LocalTensor<DTYPE_LSE> lossLocal = outQueueLoss.DeQue<DTYPE_LSE>();
        LocalTensor<DTYPE_LSE> zlossLocal = outQueueZLoss.DeQue<DTYPE_LSE>();
        // 32Bytes内存对齐
        DataCopyExtParams copyParams{1, 1 * sizeof(DTYPE_LSE), 0, 0, 0};
        DataCopyPad(lseGM[token_idx], lseLocal, copyParams);
        DataCopyPad(lossGM[token_idx], lossLocal, copyParams);
        DataCopyPad(zlossGM[token_idx], zlossLocal, copyParams);
        outQueueLse.FreeTensor(lseLocal);
        outQueueLoss.FreeTensor(lossLocal);
        outQueueZLoss.FreeTensor(zlossLocal);
    }

private:
    TPipe pipe;
    TQueue<DTYPE_LOGITS, VECIN, BUFFER_NUM> inQueueLogits, inQueueLabel;
    TQueue<DTYPE_LSE, VECOUT, BUFFER_NUM> outQueueLse, outQueueLoss, outQueueZLoss;
    TBuf<DTYPE_LOGITS, TPPosition::VECCIN> castLogitsBuf;
    TBuf<DTYPE_LSE, TPPosition::VECCIN> calcBuf, maxBuf, globalMaxBuf;

    GlobalTensor<DTYPE_LOGITS> logitsGm;
    GlobalTensor<DTYPE_LOGITS> lseGM, lossGM, zlossGM;
    GlobalTensor<DTYPE_LABELS> labelsGm;

    uint32_t token_num, vocab_size;
    uint32_t tiling_idx, each_block_token_num, tiling_vocab_size, tiling_num_vocab;
    uint32_t curr_vocab_size;

    int ignore_index;
    bool use_label_smooth, use_logits_scale, use_lse_square_scale;
    float label_smooth, logits_scale, lse_square_scale;
};

extern "C" __global__ __aicore__ void fuse_cross_entropy_loss(GM_ADDR logits, GM_ADDR labels, GM_ADDR loss, 
GM_ADDR z_loss, GM_ADDR workspace, GM_ADDR tiling) 
{
    // TOOD: user kernel impl
    KernelFuseCrossEntropyLoss op;
    op.Init(logits, labels, lse, loss, z_loss, workspace, tiling);
    op.Process();
}
