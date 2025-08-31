
#include "fuse_cross_entropy_loss_grad_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascend.h"

namespace optiling 
{
    static ge::graphStatus TilingFunc(gert::TilingContext *context)
    {

        FuseCrossEntropyLossGradTilingData tiling;
        const gert::StorageShape *logits_shape = context->GetInputShape(0);

        uint32_t token_num = logits_shape->GetStorageShape().GetDim(0);
        uint32_t vocab_size = logits_shape->GetStorageShape().GetDim(1);
        uint32_t tiling_vocab_size = std::min(uint32_t(4096 * 2), vocab_size);
        uint32_t tiling_num_vocab = (vocab_size + tiling_vocab_size - 1) / tiling_vocab_size;

        tiling.set_token_num(token_num);
        tiling.set_vocab_size(vocab_size);
        tiling.set_tiling_vocab_size(tiling_vocab_size);
        tiling.set_tiling_num_vocab(tiling_num_vocab);

        auto attrs = context->GetAttrs();
        tiling.set_label_smooth(attrs->GetFloat(0));
        tiling.set_ignore_index(attrs->GetInt(1));
        tiling.set_logits_scale(attrs->GetFloat(2));
        tiling.set_lse_square_scale(attrs->GetFloat(3));
        tiling.set_smooth_negative(attrs->GetFloat(4));

        auto ascendPlatform = 
            platform_ascend::PlatformAscendC(context->GetPlatformInfo());
        
        context->SetBlockDim(ascendPlatform.GetCoreNumAiv());
        tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
        context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
        return ge::GRAPH_SUCCESS;
    }
}

namespace ge
{
    static ge::graphStatus InferShape(gert::InferShapeContext *context)
    {
        const gert::Shape *x1_shape = context->GetInputShape(0);
        gert::Shape *y_shape = context->GetOutputShape(0);
        *y_shape = *x1_shape;
        return GRAPH_SUCCESS;
    }
}

namespace ops 
{
    class FuseCrossEntropyLossGrad : public op::OpDef 
    {
    public:
        explicit FuseCrossEntropyLossGrad(const char *name) : OpDef(name) 
        {
            this->Input("logits")
                .ParamType(REQUIRED)
                .DataType(ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16)
                .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
            this->Input("labels")
                .ParamType(REQUIRED)
                .DataType(ge::DT_INT32, ge::DT_INT32, ge::DT_INT32)
                .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
            this->Input("lse")
                .ParamType(REQUIRED)
                .DataType(ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT)
                .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
            this->Output("loss_grad")
                .ParamType(REQUIRED)
                .DataType(ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT)
                .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
            this->Output("logits_grad")
                .ParamType(REQUIRED)
                .DataType(ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT)
                .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
            this->Attr("label_smoothing").AttrType(OPTIONAL).Float(0.0);
            this->Attr("ignore_index").AttrType(OPTIONAL).Int(-100);
            this->Attr("logits_scale").AttrType(OPTIONAL).Float(1.0);
            this->Attr("lse_square_scale").AttrType(OPTIONAL).Float(0.0);
            this->Attr("smooth_negative").AttrType(OPTIONAL).Float(0.0);

            // this->SetInferShape(ge::InferShape);

            this->AICore()
                .Settiling(optiling::TilingFunc);
            this->AICore().AddConfig("ascend910b");
        }
    };

    OP_ADD(FuseCrossEntropyLossGrad);
}
