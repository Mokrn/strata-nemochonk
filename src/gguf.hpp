#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

enum GgmlType : uint32_t {
    GGML_T_F32   = 0,
    GGML_T_F16   = 1,
    GGML_T_Q4_0  = 2,
    GGML_T_Q4_1  = 3,
    GGML_T_Q5_0  = 6,
    GGML_T_Q5_1  = 7,
    GGML_T_Q8_0  = 8,
    GGML_T_Q8_1  = 9,
    GGML_T_Q2_K  = 10,
    GGML_T_Q3_K  = 11,
    GGML_T_Q4_K  = 12,
    GGML_T_Q5_K  = 13,
    GGML_T_Q6_K  = 14,
    GGML_T_Q8_K  = 15,
    GGML_T_BF16  = 30,
    GGML_T_MXFP4 = 39,
};

struct TensorInfo {
    std::string name;
    uint32_t n_dims = 0;
    uint64_t dims[4] = {1, 1, 1, 1};
    uint32_t type = 0;
    uint64_t offset = 0; // relative to data_start
    const uint8_t * data = nullptr;
    size_t nbytes = 0;
};

struct NemoHparams {
    int n_layer = 40;
    int n_layer_all = 41;
    int n_embd = 3072;
    int n_vocab = 262144;
    int n_head = 16;
    int head_dim = 256;
    int n_expert = 512;
    int n_expert_used = 10;
    int moe_latent_size = 768;
    int ssm_d_conv = 4;
    int ssm_n_group = 24;
    int ssm_d_state = 128;
    int ssm_d_inner = 1536;
    int ssm_r = 3;
    int hc_mult = 3;
    int idx_n_head = 4;
    int idx_head_dim = 128;
    int idx_top_k = 2048;
    float norm_rms_eps = 1e-5f;
    float norm_eps = 1e-6f;
    float expert_w_scale = 3.16f;
    float ssm_decay_min = 0.0f;
    bool expert_w_norm = true;
    std::vector<int> n_head_kv;
    std::vector<int> n_ff;
    std::vector<int> n_ff_exp;
};

class GgufFile {
public:
    GgufFile() = default;
    ~GgufFile();
    GgufFile(const GgufFile &) = delete;
    GgufFile & operator=(const GgufFile &) = delete;

    bool open(const std::string & path);
    const TensorInfo * find(const std::string & name) const;
    const TensorInfo & require(const std::string & name) const;
    const NemoHparams & hparams() const { return hp_; }

    static size_t block_size(uint32_t type);
    static size_t type_size(uint32_t type);
    static size_t row_bytes(uint32_t type, uint64_t ne0);

    // Slice rows [r0, r0+nr) of a 2D tensor [ne0, ne1]
    void copy_rows(const TensorInfo & t, uint64_t r0, uint64_t nr, void * dst) const;
    // Slice columns [c0, c0+nc) of a 2D tensor [ne0, ne1] (c0 and nc must be block-aligned!)
    void copy_cols(const TensorInfo & t, uint64_t c0, uint64_t nc, void * dst) const;
    // Slice single expert matrix [ne0, ne1] at expert index e from [ne0, ne1, n_exp]
    // taking rows [r0, r0+nr) or cols [c0, c0+nc)
    void copy_expert_rows(const TensorInfo & t, int e, uint64_t r0, uint64_t nr, void * dst) const;
    void copy_expert_cols(const TensorInfo & t, int e, uint64_t c0, uint64_t nc, void * dst) const;

private:
    int fd_ = -1;
    uint8_t * map_ = nullptr;
    size_t file_size_ = 0;
    size_t data_start_ = 0;
    std::unordered_map<std::string, TensorInfo> tensors_;
    NemoHparams hp_;
};
