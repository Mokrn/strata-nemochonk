#include "gguf.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {
struct Reader {
    const uint8_t * p;
    const uint8_t * end;
    template <typename T> T read() {
        T v;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string read_str() {
        uint64_t n = read<uint64_t>();
        std::string s(reinterpret_cast<const char *>(p), n);
        p += n;
        return s;
    }
};

void skip_val(Reader & r, uint32_t vt) {
    switch (vt) {
        case 0: case 1: case 7: r.p += 1; break;
        case 2: case 3: r.p += 2; break;
        case 4: case 5: case 6: r.p += 4; break;
        case 10: case 11: case 12: r.p += 8; break;
        case 8: { uint64_t n = r.read<uint64_t>(); r.p += n; break; }
        case 9: {
            uint32_t et = r.read<uint32_t>();
            uint64_t n  = r.read<uint64_t>();
            for (uint64_t i = 0; i < n; ++i) skip_val(r, et);
            break;
        }
        default: std::fprintf(stderr, "Unknown GGUF vtype %u\n", vt); std::exit(1);
    }
}

float read_float_val(Reader & r, uint32_t vt) {
    if (vt == 6) return r.read<float>();
    if (vt == 12) return (float)r.read<double>();
    if (vt == 4) return (float)r.read<uint32_t>();
    if (vt == 5) return (float)r.read<int32_t>();
    skip_val(r, vt);
    return 0.0f;
}

int64_t read_int_val(Reader & r, uint32_t vt) {
    if (vt == 4) return (int64_t)r.read<uint32_t>();
    if (vt == 5) return (int64_t)r.read<int32_t>();
    if (vt == 10) return (int64_t)r.read<uint64_t>();
    if (vt == 11) return r.read<int64_t>();
    skip_val(r, vt);
    return 0;
}

std::vector<int> read_int_arr(Reader & r, uint32_t vt) {
    std::vector<int> out;
    if (vt != 9) { skip_val(r, vt); return out; }
    uint32_t et = r.read<uint32_t>();
    uint64_t n  = r.read<uint64_t>();
    out.reserve(n);
    for (uint64_t i = 0; i < n; ++i) out.push_back((int)read_int_val(r, et));
    return out;
}
} // namespace

size_t GgufFile::block_size(uint32_t type) {
    switch (type) {
        case GGML_T_F32: case GGML_T_F16: case GGML_T_BF16: return 1;
        case GGML_T_Q4_0: case GGML_T_Q4_1: case GGML_T_Q5_0: case GGML_T_Q5_1:
        case GGML_T_Q8_0: case GGML_T_Q8_1: case GGML_T_MXFP4: return 32;
        case GGML_T_Q2_K: case GGML_T_Q3_K: case GGML_T_Q4_K: case GGML_T_Q5_K:
        case GGML_T_Q6_K: case GGML_T_Q8_K: return 256;
        default: std::fprintf(stderr, "Unsupported ggml type %u\n", type); std::exit(1);
    }
}

size_t GgufFile::type_size(uint32_t type) {
    switch (type) {
        case GGML_T_F32:   return 4;
        case GGML_T_F16:   return 2;
        case GGML_T_BF16:  return 2;
        case GGML_T_Q4_0:  return 18;
        case GGML_T_Q4_1:  return 20;
        case GGML_T_Q5_0:  return 22;
        case GGML_T_Q5_1:  return 24;
        case GGML_T_Q8_0:  return 34;
        case GGML_T_Q8_1:  return 36;
        case GGML_T_Q2_K:  return 84;
        case GGML_T_Q3_K:  return 110;
        case GGML_T_Q4_K:  return 144;
        case GGML_T_Q5_K:  return 176;
        case GGML_T_Q6_K:  return 210;
        case GGML_T_Q8_K:  return 292;
        case GGML_T_MXFP4: return 17;
        default: std::fprintf(stderr, "Unsupported ggml type %u\n", type); std::exit(1);
    }
}

size_t GgufFile::row_bytes(uint32_t type, uint64_t ne0) {
    size_t bs = block_size(type);
    return (ne0 / bs) * type_size(type);
}

GgufFile::~GgufFile() {
    if (map_ && file_size_) munmap(map_, file_size_);
    if (fd_ >= 0) close(fd_);
}

bool GgufFile::open(const std::string & path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) { std::perror("open gguf"); return false; }
    struct stat st{};
    if (fstat(fd_, &st) != 0) { std::perror("fstat gguf"); return false; }
    file_size_ = (size_t)st.st_size;
    void * m = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (m == MAP_FAILED) { std::perror("mmap gguf"); return false; }
    map_ = static_cast<uint8_t *>(m);

    Reader r{map_, map_ + file_size_};
    if (std::memcmp(r.p, "GGUF", 4) != 0) { std::fprintf(stderr, "Bad GGUF magic\n"); return false; }
    r.p += 4;
    uint32_t ver = r.read<uint32_t>();
    uint64_t n_tensors = r.read<uint64_t>();
    uint64_t n_kv = r.read<uint64_t>();
    (void)ver;

    size_t alignment = 32;
    int nextn = 1;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string k = r.read_str();
        uint32_t vt = r.read<uint32_t>();
        if (k == "general.alignment") alignment = (size_t)read_int_val(r, vt);
        else if (k == "nemochonk.block_count") hp_.n_layer_all = (int)read_int_val(r, vt);
        else if (k == "nemochonk.nextn_predict_layers") nextn = (int)read_int_val(r, vt);
        else if (k == "nemochonk.embedding_length") hp_.n_embd = (int)read_int_val(r, vt);
        else if (k == "nemochonk.vocab_size") hp_.n_vocab = (int)read_int_val(r, vt);
        else if (k == "nemochonk.attention.head_count") hp_.n_head = (int)read_int_val(r, vt);
        else if (k == "nemochonk.attention.key_length") hp_.head_dim = (int)read_int_val(r, vt);
        else if (k == "nemochonk.attention.layer_norm_rms_epsilon") hp_.norm_rms_eps = read_float_val(r, vt);
        else if (k == "nemochonk.attention.layer_norm_epsilon") hp_.norm_eps = read_float_val(r, vt);
        else if (k == "nemochonk.expert_count") hp_.n_expert = (int)read_int_val(r, vt);
        else if (k == "nemochonk.expert_used_count") hp_.n_expert_used = (int)read_int_val(r, vt);
        else if (k == "nemochonk.moe_latent_size") hp_.moe_latent_size = (int)read_int_val(r, vt);
        else if (k == "nemochonk.expert_weights_scale") hp_.expert_w_scale = read_float_val(r, vt);
        else if (k == "nemochonk.expert_weights_norm") hp_.expert_w_norm = (vt == 7) ? (r.read<uint8_t>() != 0) : true;
        else if (k == "nemochonk.ssm.conv_kernel") hp_.ssm_d_conv = (int)read_int_val(r, vt);
        else if (k == "nemochonk.ssm.group_count") hp_.ssm_n_group = (int)read_int_val(r, vt);
        else if (k == "nemochonk.ssm.state_size") hp_.ssm_d_state = (int)read_int_val(r, vt);
        else if (k == "nemochonk.ssm.inner_size") hp_.ssm_d_inner = (int)read_int_val(r, vt);
        else if (k == "nemochonk.ssm.decay_min") hp_.ssm_decay_min = read_float_val(r, vt);
        else if (k == "nemochonk.hyper_connection.count") hp_.hc_mult = (int)read_int_val(r, vt);
        else if (k == "nemochonk.attention.indexer.head_count") hp_.idx_n_head = (int)read_int_val(r, vt);
        else if (k == "nemochonk.attention.indexer.key_length") hp_.idx_head_dim = (int)read_int_val(r, vt);
        else if (k == "nemochonk.attention.indexer.top_k") hp_.idx_top_k = (int)read_int_val(r, vt);
        else if (k == "nemochonk.attention.head_count_kv") hp_.n_head_kv = read_int_arr(r, vt);
        else if (k == "nemochonk.feed_forward_length") hp_.n_ff = read_int_arr(r, vt);
        else if (k == "nemochonk.expert_feed_forward_length") hp_.n_ff_exp = read_int_arr(r, vt);
        else skip_val(r, vt);
    }
    hp_.n_layer = hp_.n_layer_all - nextn;

    std::vector<TensorInfo> infos;
    infos.reserve(n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorInfo ti;
        ti.name = r.read_str();
        ti.n_dims = r.read<uint32_t>();
        for (uint32_t d = 0; d < ti.n_dims; ++d) ti.dims[d] = r.read<uint64_t>();
        ti.type = r.read<uint32_t>();
        ti.offset = r.read<uint64_t>();
        uint64_t rows = ti.dims[1] * ti.dims[2] * ti.dims[3];
        ti.nbytes = row_bytes(ti.type, ti.dims[0]) * rows;
        infos.push_back(std::move(ti));
    }

    size_t hdr_end = (size_t)(r.p - map_);
    data_start_ = (hdr_end + alignment - 1) / alignment * alignment;
    for (auto & ti : infos) {
        ti.data = map_ + data_start_ + ti.offset;
        tensors_[ti.name] = std::move(ti);
    }
    std::fprintf(stderr, "GGUF loaded: %zu tensors, n_layer=%d (+%d mtp), n_embd=%d, n_vocab=%d\n",
                 tensors_.size(), hp_.n_layer, nextn, hp_.n_embd, hp_.n_vocab);
    return true;
}

const TensorInfo * GgufFile::find(const std::string & name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const TensorInfo & GgufFile::require(const std::string & name) const {
    const TensorInfo * t = find(name);
    if (!t) {
        std::fprintf(stderr, "Missing required tensor: %s\n", name.c_str());
        std::exit(1);
    }
    return *t;
}

void GgufFile::copy_rows(const TensorInfo & t, uint64_t r0, uint64_t nr, void * dst) const {
    size_t rb = row_bytes(t.type, t.dims[0]);
    std::memcpy(dst, t.data + r0 * rb, nr * rb);
}

void GgufFile::copy_cols(const TensorInfo & t, uint64_t c0, uint64_t nc, void * dst) const {
    size_t bs = block_size(t.type);
    size_t ts = type_size(t.type);
    if ((c0 % bs) != 0 || (nc % bs) != 0) {
        std::fprintf(stderr, "Unaligned copy_cols for %s: c0=%lu nc=%lu bs=%zu\n",
                     t.name.c_str(), (unsigned long)c0, (unsigned long)nc, bs);
        std::exit(1);
    }
    size_t src_rb = (t.dims[0] / bs) * ts;
    size_t dst_rb = (nc / bs) * ts;
    size_t off_b  = (c0 / bs) * ts;
    uint8_t * d = static_cast<uint8_t *>(dst);
    for (uint64_t row = 0; row < t.dims[1]; ++row) {
        std::memcpy(d + row * dst_rb, t.data + row * src_rb + off_b, dst_rb);
    }
}

void GgufFile::copy_expert_rows(const TensorInfo & t, int e, uint64_t r0, uint64_t nr, void * dst) const {
    size_t rb = row_bytes(t.type, t.dims[0]);
    const uint8_t * base = t.data + (size_t)e * t.dims[1] * rb;
    std::memcpy(dst, base + r0 * rb, nr * rb);
}

void GgufFile::copy_expert_cols(const TensorInfo & t, int e, uint64_t c0, uint64_t nc, void * dst) const {
    size_t bs = block_size(t.type);
    size_t ts = type_size(t.type);
    size_t src_rb = (t.dims[0] / bs) * ts;
    size_t dst_rb = (nc / bs) * ts;
    size_t off_b  = (c0 / bs) * ts;
    const uint8_t * base = t.data + (size_t)e * t.dims[1] * src_rb;
    uint8_t * d = static_cast<uint8_t *>(dst);
    for (uint64_t row = 0; row < t.dims[1]; ++row) {
        std::memcpy(d + row * dst_rb, base + row * src_rb + off_b, dst_rb);
    }
}
