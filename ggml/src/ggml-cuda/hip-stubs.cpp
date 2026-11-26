#include "a7-gdn.cuh"
#include "allreduce-p2p.cuh"
#include "moe-f16tc.cuh"

bool ggml_cuda_a7_gdn_ffn_supported(int, const ggml_tensor *) {
    return false;
}

bool ggml_cuda_p2p_ar_reserve(ggml_cuda_p2p_ar *, size_t) {
    return false;
}

void ggml_cuda_op_allreduce(ggml_backend_cuda_context &, ggml_tensor *) {
}

bool ggml_cuda_moe_f16tc_ok(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, int) {
    return false;
}

bool ggml_cuda_moe_f16tc_fuse_enabled() {
    return false;
}

void ggml_cuda_moe_f16tc_fused(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
}

void ggml_cuda_op_a7_gdn_ffn(ggml_backend_cuda_context &, ggml_tensor *) {
}

void ggml_cuda_op_a7_gdn_attn(ggml_backend_cuda_context &, ggml_tensor *) {
}

bool ggml_cuda_a7_gdn_attn_supported(int, const ggml_tensor *) {
    return false;
}

ggml_cuda_p2p_ar * ggml_cuda_p2p_ar_init(const int *, size_t) {
    return nullptr;
}

void ggml_cuda_p2p_ar_free(ggml_cuda_p2p_ar *) {
}

void ggml_cuda_p2p_ar_set_params(ggml_cuda_p2p_ar *, size_t, ggml_tensor *) {
}

void ggml_cuda_mul_mat_id_f16tc(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
}
