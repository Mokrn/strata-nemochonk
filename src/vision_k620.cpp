#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static const char * kB64Chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

static std::string b64_encode(const uint8_t * data, size_t len) {
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = (uint32_t)data[i] << 16;
        if (i + 1 < len) v |= (uint32_t)data[i + 1] << 8;
        if (i + 2 < len) v |= (uint32_t)data[i + 2];
        out.push_back(kB64Chars[(v >> 18) & 0x3F]);
        out.push_back(kB64Chars[(v >> 12) & 0x3F]);
        out.push_back((i + 1 < len) ? kB64Chars[(v >> 6) & 0x3F] : '=');
        out.push_back((i + 2 < len) ? kB64Chars[v & 0x3F] : '=');
    }
    return out;
}

static std::string b64_decode(const std::string & in) {
    static int8_t T[256];
    static bool init = false;
    if (!init) {
        std::memset(T, -1, sizeof(T));
        for (int i = 0; i < 64; ++i) T[(uint8_t)kB64Chars[i]] = (int8_t)i;
        init = true;
    }
    std::string out;
    out.reserve((in.size() * 3) / 4);
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : in) {
        if (c == '=') break;
        int d = T[c];
        if (d == -1) continue;
        val = (val << 6) + (uint32_t)d;
        valb += 6;
        if (valb >= 0) {
            out.push_back((char)((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

static int run_daemon(
        const std::string & model_path,
        const std::string & mmproj_path,
        bool use_cpu,
        bool vocab_only,
        int n_threads,
        int max_img_toks) {
    llama_log_set([](enum ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();

    llama_model_params lm_params = llama_model_default_params();
    lm_params.vocab_only = true;
    lm_params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), lm_params);
    if (!model) {
        std::fprintf(stderr, "ERROR: failed to load vocab-only model: %s\n", model_path.c_str());
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    int n_embd = llama_model_n_embd_inp(model);
    if (n_embd <= 0) n_embd = 3072;

    mtmd_context * mctx = nullptr;
    if (!vocab_only && !mmproj_path.empty()) {
        size_t vram_free_before = 0, vram_total = 0;
        if (!use_cpu) cudaMemGetInfo(&vram_free_before, &vram_total);
        auto t0 = std::chrono::steady_clock::now();
        mtmd_context_params mp = mtmd_context_params_default();
        mp.use_gpu = !use_cpu;
        mp.print_timings = false;
        mp.n_threads = n_threads;
        mp.media_marker = mtmd_default_marker();
        if (max_img_toks > 0) mp.image_max_tokens = max_img_toks;
        mctx = mtmd_init_from_file(mmproj_path.c_str(), model, mp);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!mctx) {
            std::fprintf(stderr, "ERROR: failed to init mtmd context from %s\n", mmproj_path.c_str());
            llama_model_free(model);
            return 1;
        }
        if (!use_cpu) {
            size_t vf = 0;
            cudaMemGetInfo(&vf, &vram_total);
            std::fprintf(stderr, "[vision] loaded GPU mmproj in %.1f ms | used=%.1f MiB / %.1f MiB (free=%.1f MiB)\n",
                         ms, (vram_free_before - vf) / (1024.0 * 1024.0),
                         vram_total / (1024.0 * 1024.0), vf / (1024.0 * 1024.0));
        } else {
            std::fprintf(stderr, "[vision] loaded CPU mmproj (%d threads) in %.1f ms\n", n_threads, ms);
        }
    }

    const char * backend = (!mctx) ? "none" : (use_cpu ? "cpu" : "gpu");
    std::printf("READY vocab=%d vision=%d backend=%s max_img_tokens=%d n_embd=%d\n",
                n_vocab, mctx ? 1 : 0, backend, max_img_toks, n_embd);
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;

        if (line == "QUIT") {
            break;
        } else if (line.rfind("DUMP_PIECES ", 0) == 0) {
            std::string out_path = line.substr(12);
            std::ofstream ofs(out_path, std::ios::binary);
            if (!ofs) {
                std::printf("ERR cannot write %s\n", out_path.c_str());
                std::fflush(stdout);
                continue;
            }
            uint32_t hdr[2] = { 0x544F4B50U, (uint32_t)n_vocab };
            ofs.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
            std::vector<char> buf(512);
            for (int32_t id = 0; id < n_vocab; ++id) {
                int nr = llama_token_to_piece(vocab, id, buf.data(), (int32_t)buf.size(), 0, true);
                if (nr < 0) { buf.resize(-nr + 16); nr = llama_token_to_piece(vocab, id, buf.data(), (int32_t)buf.size(), 0, true); }
                std::string raw(buf.data(), nr > 0 ? (size_t)nr : 0);
                int nc = llama_token_to_piece(vocab, id, buf.data(), (int32_t)buf.size(), 0, false);
                if (nc < 0) { buf.resize(-nc + 16); nc = llama_token_to_piece(vocab, id, buf.data(), (int32_t)buf.size(), 0, false); }
                std::string clean(buf.data(), nc > 0 ? (size_t)nc : 0);
                uint16_t rl = (uint16_t)std::min<size_t>(raw.size(), 65535);
                uint16_t cl = (uint16_t)std::min<size_t>(clean.size(), 65535);
                ofs.write(reinterpret_cast<const char *>(&rl), sizeof(rl));
                ofs.write(reinterpret_cast<const char *>(&cl), sizeof(cl));
                if (rl) ofs.write(raw.data(), rl);
                if (cl) ofs.write(clean.data(), cl);
            }
            ofs.close();
            std::printf("OK %d\n", n_vocab);
            std::fflush(stdout);
        } else if (line.rfind("ENC_TEXT", 0) == 0) {
            std::string b64 = (line.size() > 9) ? line.substr(9) : "";
            std::string text = b64_decode(b64);
            std::vector<llama_token> toks(text.size() + 64);
            int n = llama_tokenize(vocab, text.c_str(), (int32_t)text.size(), toks.data(), (int32_t)toks.size(), false, true);
            if (n < 0) {
                toks.resize(-n + 16);
                n = llama_tokenize(vocab, text.c_str(), (int32_t)text.size(), toks.data(), (int32_t)toks.size(), false, true);
            }
            std::printf("TOKS ");
            for (int i = 0; i < n; ++i) {
                if (i) std::printf(",");
                std::printf("%d", toks[i]);
            }
            std::printf("\n");
            std::fflush(stdout);
        } else if (line.rfind("DEC_TEXT", 0) == 0) {
            std::string csv = (line.size() > 9) ? line.substr(9) : "";
            std::vector<llama_token> toks;
            size_t i = 0;
            while (i < csv.size()) {
                if (csv[i] == '-' || (csv[i] >= '0' && csv[i] <= '9')) {
                    toks.push_back((llama_token)std::atoi(csv.c_str() + i));
                    if (csv[i] == '-') ++i;
                    while (i < csv.size() && csv[i] >= '0' && csv[i] <= '9') ++i;
                } else {
                    ++i;
                }
            }
            std::vector<char> out(toks.size() * 16 + 256);
            int n = llama_detokenize(vocab, toks.data(), (int32_t)toks.size(), out.data(), (int32_t)out.size(), false, true);
            if (n < 0) {
                out.resize(-n + 256);
                n = llama_detokenize(vocab, toks.data(), (int32_t)toks.size(), out.data(), (int32_t)out.size(), false, true);
            }
            std::string b64 = b64_encode(reinterpret_cast<const uint8_t *>(out.data()), n > 0 ? (size_t)n : 0);
            std::printf("TEXT %s\n", b64.c_str());
            std::fflush(stdout);
        } else if (line.rfind("ENC_IMG ", 0) == 0) {
            if (!mctx) {
                std::printf("ERR vision disabled\n");
                std::fflush(stdout);
                continue;
            }
            std::istringstream iss(line.substr(8));
            std::string img_path, out_path;
            iss >> img_path >> out_path;
            if (img_path.empty() || out_path.empty()) {
                std::printf("ERR bad ENC_IMG args\n");
                std::fflush(stdout);
                continue;
            }
            mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
            auto bw = mtmd_helper_bitmap_init_from_file(mctx, img_path.c_str(), false, opt);
            if (!bw.bitmap) {
                std::printf("ERR failed to load image\n");
                std::fflush(stdout);
                continue;
            }
            std::string marker = mtmd_default_marker();
            mtmd_input_text inp_txt;
            inp_txt.text = marker.c_str();
            inp_txt.text_len = marker.size();
            inp_txt.add_special = false;
            inp_txt.parse_special = true;

            mtmd_input_chunks * chunks = mtmd_input_chunks_init();
            const mtmd_bitmap * bmp_arr[1] = { bw.bitmap };
            int32_t rc = mtmd_tokenize(mctx, chunks, &inp_txt, bmp_arr, 1);
            if (rc != 0) {
                mtmd_input_chunks_free(chunks);
                mtmd_bitmap_free(bw.bitmap);
                std::printf("ERR mtmd_tokenize rc=%d\n", rc);
                std::fflush(stdout);
                continue;
            }
            std::vector<int32_t> sub_seq_ids;
            std::vector<float> img_embds;
            int32_t local_img_idx = 0;
            bool ok = true;
            auto t0 = std::chrono::steady_clock::now();
            const size_t n_chunks = mtmd_input_chunks_size(chunks);
            for (size_t ci = 0; ci < n_chunks; ++ci) {
                const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, ci);
                auto ctype = mtmd_input_chunk_get_type(ch);
                if (ctype == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                    size_t nt = 0;
                    const llama_token * toks = mtmd_input_chunk_get_tokens_text(ch, &nt);
                    for (size_t k = 0; k < nt; ++k) sub_seq_ids.push_back((int32_t)toks[k]);
                } else {
                    if (mtmd_encode_chunk(mctx, ch) != 0) { ok = false; break; }
                    const size_t n_img_t = mtmd_input_chunk_get_n_tokens(ch);
                    const float * embd = mtmd_get_output_embd(mctx);
                    if (!embd) { ok = false; break; }
                    for (size_t k = 0; k < n_img_t; ++k) {
                        sub_seq_ids.push_back(~local_img_idx);
                        ++local_img_idx;
                    }
                    img_embds.insert(img_embds.end(), embd, embd + n_img_t * (size_t)n_embd);
                }
            }
            double enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            mtmd_input_chunks_free(chunks);
            mtmd_bitmap_free(bw.bitmap);
            if (!ok) {
                std::printf("ERR mtmd_encode_chunk failed\n");
                std::fflush(stdout);
                continue;
            }
            std::ofstream ofs(out_path, std::ios::binary);
            if (!ofs) {
                std::printf("ERR cannot write %s\n", out_path.c_str());
                std::fflush(stdout);
                continue;
            }
            int32_t hdr[4] = { 0x494D4745, (int32_t)sub_seq_ids.size(), local_img_idx, n_embd };
            ofs.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
            ofs.write(reinterpret_cast<const char *>(sub_seq_ids.data()), sub_seq_ids.size() * sizeof(int32_t));
            ofs.write(reinterpret_cast<const char *>(img_embds.data()), img_embds.size() * sizeof(float));
            ofs.close();
            std::printf("OK %zu %d %.1f\n", sub_seq_ids.size(), local_img_idx, enc_ms);
            std::fflush(stdout);
        } else {
            std::printf("ERR unknown command\n");
            std::fflush(stdout);
        }
    }

    if (mctx) mtmd_free(mctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

static void print_usage() {
    std::fprintf(stderr,
        "Usage: vision_k620 --daemon --model <text.gguf> [--mmproj <mmproj.gguf>] [--max-img-tokens 1024] [--cpu] [--threads N] [--vocab-only]\n"
        "   or: vision_k620 --model <text.gguf> --mmproj <mmproj.gguf> --image <img.png> "
        "--prompt <text_with_<__media__>> --out <mixed.bin> [--cpu] [--threads N] [--dump-embd <f32>]\n");
}

int main(int argc, char ** argv) {
    std::string model_path, mmproj_path, img_path, prompt, prompt_file, out_path, dump_path;
    bool use_cpu = false;
    bool daemon_mode = false;
    bool vocab_only = false;
    int n_threads = 12;
    int max_img_toks = -1;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--mmproj" && i + 1 < argc) mmproj_path = argv[++i];
        else if (a == "--image" && i + 1 < argc) img_path = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--prompt-file" && i + 1 < argc) prompt_file = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--dump-embd" && i + 1 < argc) dump_path = argv[++i];
        else if (a == "--threads" && i + 1 < argc) n_threads = std::atoi(argv[++i]);
        else if (a == "--max-img-tokens" && i + 1 < argc) max_img_toks = std::atoi(argv[++i]);
        else if (a == "--cpu") use_cpu = true;
        else if (a == "--daemon") daemon_mode = true;
        else if (a == "--vocab-only") vocab_only = true;
    }

    if (daemon_mode) {
        if (model_path.empty()) { print_usage(); return 1; }
        return run_daemon(model_path, mmproj_path, use_cpu, vocab_only, n_threads, max_img_toks);
    }

    if (!prompt_file.empty()) { std::ifstream pf(prompt_file); prompt.assign((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>()); }
    if (model_path.empty() || mmproj_path.empty() || img_path.empty() || prompt.empty() || out_path.empty()) {
        print_usage();
        return 1;
    }

    size_t vram_free_before = 0, vram_total = 0;
    if (!use_cpu) cudaMemGetInfo(&vram_free_before, &vram_total);

    llama_backend_init();
    llama_model_params lm_params = llama_model_default_params();
    lm_params.vocab_only = true;
    lm_params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), lm_params);
    if (!model) {
        std::fprintf(stderr, "ERROR: failed to load vocab-only model: %s\n", model_path.c_str());
        return 1;
    }
    int n_embd = llama_model_n_embd_inp(model);
    if (n_embd <= 0) n_embd = 3072;

    auto t_load0 = std::chrono::steady_clock::now();
    mtmd_context_params mp = mtmd_context_params_default();
    mp.use_gpu = !use_cpu;
    mp.print_timings = false;
    mp.n_threads = n_threads;
    mp.media_marker = mtmd_default_marker();
    if (max_img_toks > 0) mp.image_max_tokens = max_img_toks;
    mtmd_context * mctx = mtmd_init_from_file(mmproj_path.c_str(), model, mp);
    double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();
    if (!mctx) {
        std::fprintf(stderr, "ERROR: failed to init mtmd context from %s\n", mmproj_path.c_str());
        llama_model_free(model);
        return 1;
    }

    size_t vram_free_loaded = 0;
    if (!use_cpu) {
        cudaMemGetInfo(&vram_free_loaded, &vram_total);
        std::fprintf(stderr, "mtmd loaded (%s) in %.1f ms | VRAM used=%.1f MiB / %.1f MiB (free=%.1f MiB)\n",
                     use_cpu ? "CPU" : "GPU", load_ms,
                     (vram_free_before - vram_free_loaded) / (1024.0 * 1024.0),
                     vram_total / (1024.0 * 1024.0),
                     vram_free_loaded / (1024.0 * 1024.0));
    } else {
        std::fprintf(stderr, "mtmd loaded (CPU, %d threads) in %.1f ms\n", n_threads, load_ms);
    }

    mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
    auto bw = mtmd_helper_bitmap_init_from_file(mctx, img_path.c_str(), false, opt);
    if (!bw.bitmap) {
        std::fprintf(stderr, "ERROR: failed to load image %s\n", img_path.c_str());
        mtmd_free(mctx);
        llama_model_free(model);
        return 1;
    }

    size_t mp_pos = prompt.find("<__media__>");
    if (mp_pos != std::string::npos && std::string(mtmd_default_marker()) != "<__media__>") {
        prompt.replace(mp_pos, 11, mtmd_default_marker());
    }
    mtmd_input_text inp_txt;
    inp_txt.text = prompt.c_str();
    inp_txt.text_len = prompt.size();
    inp_txt.add_special = false;
    inp_txt.parse_special = true;

    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const mtmd_bitmap * bmp_arr[1] = { bw.bitmap };
    int32_t rc = mtmd_tokenize(mctx, chunks, &inp_txt, bmp_arr, 1);
    if (rc != 0) {
        std::fprintf(stderr, "ERROR: mtmd_tokenize failed rc=%d\n", rc);
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bw.bitmap);
        mtmd_free(mctx);
        llama_model_free(model);
        return 1;
    }

    const size_t n_chunks = mtmd_input_chunks_size(chunks);
    std::vector<int32_t> seq_ids;
    std::vector<float> img_embds;
    int32_t img_idx = 0;

    for (size_t ci = 0; ci < n_chunks; ++ci) {
        const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, ci);
        auto ctype = mtmd_input_chunk_get_type(ch);
        if (ctype == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t nt = 0;
            const llama_token * toks = mtmd_input_chunk_get_tokens_text(ch, &nt);
            for (size_t k = 0; k < nt; ++k) seq_ids.push_back((int32_t)toks[k]);
        } else {
            auto t0 = std::chrono::steady_clock::now();
            if (mtmd_encode_chunk(mctx, ch) != 0) return 1;
            double ms_cold = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const size_t n_img_t = mtmd_input_chunk_get_n_tokens(ch);
            const float * embd = mtmd_get_output_embd(mctx);
            if (!embd) return 1;
            if (!use_cpu) {
                size_t vf = 0, vt = 0;
                cudaMemGetInfo(&vf, &vt);
                std::fprintf(stderr, "ENCODED (GPU): img_toks=%zu n_embd=%d ms=%.1f | VRAM used=%.1f MiB (free=%.1f MiB)\n",
                             n_img_t, n_embd, ms_cold,
                             (vram_free_before - vf) / (1024.0 * 1024.0), vf / (1024.0 * 1024.0));
            }
            for (size_t k = 0; k < n_img_t; ++k) {
                seq_ids.push_back(~img_idx);
                ++img_idx;
            }
            img_embds.insert(img_embds.end(), embd, embd + n_img_t * (size_t)n_embd);
        }
    }

    std::ofstream ofs(out_path, std::ios::binary);
    int32_t hdr[4] = { 0x564D4958, (int32_t)seq_ids.size(), img_idx, n_embd };
    ofs.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char *>(seq_ids.data()), seq_ids.size() * sizeof(int32_t));
    ofs.write(reinterpret_cast<const char *>(img_embds.data()), img_embds.size() * sizeof(float));
    ofs.close();

    if (!dump_path.empty()) {
        std::ofstream df(dump_path, std::ios::binary);
        df.write(reinterpret_cast<const char *>(img_embds.data()), img_embds.size() * sizeof(float));
        df.close();
    }

    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bw.bitmap);
    mtmd_free(mctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
