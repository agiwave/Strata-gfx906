// src/kernels/cuda/elementwise.cu - P2.S5's glue kernels.  See the header for why each exists.
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int THREADS = 256;



/// `ggml_compute_softplus_f32`: `log1p(exp(x))`, with the large-x branch that avoids overflow.
///
/// The branch is not cosmetic. `exp(89)` overflows f32 and `exp(20)` is already 4.85e8 where `log1p` loses
/// relative precision; above 20 the function is `x` to within f32 anyway.






// `dst[i] += src[i]`.  See the header: this is what lets R4's GPU half and CPU half run at the same
// time and still add up to one `parts` buffer.








/// A bounded launch: a zero-length grid is illegal, and `n == 0` is a real call (an empty selection).
inline unsigned grid_for(int64_t n) { return (unsigned) ((n + THREADS - 1) / THREADS); }

/// One WARP per row, reduced through shuffles.  The rows here are short and few - (24, 256), (2, 256),
/// (4, 128) - so a block-per-row tree would spend its time in `__syncthreads` for 8 warps of 32, and the whole
/// call is 30 rows.  A warp reduction with NO shared memory and NO barrier is the shape that fits.


void sync_if_needed(void* stream, const char* what) {
    if (stream != nullptr) return;
    const strata::rt::Error e = strata::rt::device_sync();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "%s: %s\n", what, strata::rt::error_string(e));
        std::exit(1);
    }
}

bool check_launch(const char* what) {
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "%s launch: %s\n", what, strata::rt::error_string(e));
        std::exit(1);
    }
    return true;
}

}  // namespace

void embedding_gather(const uint8_t* codes, const float* scales, const float* offsets,
                      int64_t n, int code_bits, int code_bias, int group_elems,
                      float* out, void* stream) {
    if (n <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("embedding_gather_kernel"), ::strata::rt::to_dim3((grid_for(n))), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), codes, scales, offsets, n, code_bits, code_bias, group_elems, out);
    check_launch("embedding_gather");
}

void gdn_gate(const float* alpha, const float* dt, const float* ssm_a, float* gate, int64_t n_tokens,
              int64_t h_v, void* stream) {
    if (n_tokens <= 0 || h_v <= 0) return;
    const int64_t n = n_tokens * h_v;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_gate_kernel"), ::strata::rt::to_dim3((grid_for(n))), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), alpha, dt, ssm_a, gate, h_v);
    check_launch("gdn_gate");
    sync_if_needed(stream, "gdn_gate");
}

void scale_inplace(float* x, int64_t n, float s, void* stream) {
    if (n <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("scale_kernel"), ::strata::rt::to_dim3((grid_for(n))), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x, n, s);
    check_launch("scale_inplace");
    sync_if_needed(stream, "scale_inplace");
}

void add_inplace(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("add_kernel"), ::strata::rt::to_dim3((grid_for(n))), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), dst, src, n);
    check_launch("add_inplace");
    sync_if_needed(stream, "add_inplace");
}

void f32_to_f16_bulk(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("to_f16_kernel"), ::strata::rt::to_dim3((grid_for(n))), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x, y, n);
    check_launch("f32_to_f16_bulk");
    sync_if_needed(stream, "f32_to_f16_bulk");
}

void f32_to_bf16_bulk(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_to_bf16_kernel_v0), ::strata::rt::to_dim3((grid_for(n))), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x, y, n);
    check_launch("f32_to_bf16_bulk");
    sync_if_needed(stream, "f32_to_bf16_bulk");
}

void silu_inplace(float* x, int64_t n, void* stream) {
    if (n <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("silu_kernel"), ::strata::rt::to_dim3((grid_for(n))), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x, n);
    check_launch("silu_inplace");
    sync_if_needed(stream, "silu_inplace");
}

/// THE DOORBELL.  One thread, one INCREMENT - the cost is the launch, and inside a graph that is paid once.
///
/// **IT INCREMENTS THE MEMORY, AND IT DOES NOT TAKE THE VALUE AS AN ARGUMENT.**  The first version did -
/// doorbell_ring(d_seq, *(h_seq) + 1u) - and that is a CLONED LITERAL: the expression is evaluated on the HOST
/// at CAPTURE time, so the graph rings 1 on every replay and a host waiting for a change waits forever.  It
/// would have looked like a working doorbell on the first token, which is the worst way for it to be wrong.
/// **THE FENCE IS NOT DECORATION, AND ITS ABSENCE WAS COSTING ~10 ms PER TOKEN ON THE HOST SIDE.**
///
/// The ring PUBLISHES three buffers the host is about to read - `h_x_f`, `h_ids`, `h_weights` - so the increment
/// must be ordered after their writes, or the host can observe the ring and then read a payload that has not
/// landed.  `__threadfence_system()` is what orders them, and it covers the HOST as well as the device, which is
/// the whole point: the reader is the CPU.
///
/// Without it the host loop was compensating with a driver call.  `session_loop` polled with `cudaEventQuery`
/// on EVERY spin iteration, because round 195 had measured that a memory-only spin never saw the datum flip -
/// and that measurement was right about the symptom and wrong about the cause.  The cause is this missing fence:
/// the write was not ordered into host-visible memory, so no amount of reading it would show it, and the driver
/// call was flushing the whole pipeline enough to make it appear.  A 10-22 us driver call per iteration is a
/// very expensive substitute for one fence instruction.
///
/// **THE STORE IS VOLATILE**, like `doorbell_publish_kernel`'s.  On RDNA4 (gfx1201) a plain store to mapped pinned
/// memory stays in the GPU's L2 until the stream is synchronized - the host never saw the ring (tests/hip/handoff:
/// 0 of 100 rings seen without a sync; volatile, a system-scope atomic store or a fence after the store: 100 of 100).




void doorbell_wait(const uint32_t* d_flag, const uint32_t* d_seq, void* stream) {
    if (d_flag == nullptr || d_seq == nullptr) return;
    const void* const kernel =
        ::strata::ace::detail::lookup_cached("doorbell_wait_kernel", ::strata::ace::detail::join_keys());
    ::strata::rt::launch_kernel(::strata::ace::kref(kernel), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((1)),
                                (size_t)(0), (::strata::rt::Stream) stream, d_flag, d_seq);
    check_launch("doorbell_wait");
}



// the CPU rows of a verify window, skipping the rows the GPU plan computes itself (the
// pool writes +0.0 into those, so this writes +0.0 too): block = row, the plan's hit rows `dst[0, *count)`.

namespace {






}  // namespace
void signal_stream_done(uint32_t* d_ptr, uint32_t val, void* stream) {
    if (d_ptr != nullptr) {
        const void* const kernel =
            ::strata::ace::detail::lookup_cached("signal_done_kernel", ::strata::ace::detail::join_keys());
        ::strata::rt::launch_kernel(::strata::ace::kref(kernel), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((1)),
                                    (size_t)(0), (::strata::rt::Stream) stream, d_ptr, (unsigned int) val);
    }
}
void scatter_rows_f32(const float* src, float* dst, const int32_t* rows, int64_t n, int64_t width, void* stream) {
    if (n <= 0) return;
    if ((width & 3) != 0 || ((uintptr_t) dst & 15) != 0 || ((uintptr_t) src & 15) != 0) {
        std::fprintf(stderr, "scatter_rows_f32: width must be a multiple of 4 and both pointers 16-byte aligned\n");
        std::exit(1);
    }
    const void* const kernel =
        ::strata::ace::detail::lookup_cached("scatter_rows_kernel", ::strata::ace::detail::join_keys());
    ::strata::rt::launch_kernel(::strata::ace::kref(kernel), ::strata::rt::to_dim3((unsigned) n),
                                ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream) stream,
                                src, dst, rows, (long long) n, (long long) width);
}
void scatter_rows_and_signal_f32(const float* src, float* dst, const int32_t* rows, int64_t n, int64_t width,
                                 uint32_t* d_done_ptr, uint32_t val, int* d_blocks_finished, void* stream,
                                 uint32_t* d_flag_ptr, uint32_t flag_val) {
    if (n <= 0) return;
    if ((width & 3) != 0 || ((uintptr_t) dst & 15) != 0 || ((uintptr_t) src & 15) != 0) {
        std::fprintf(stderr, "scatter_rows_and_signal_f32: width must be a multiple of 4 and both pointers 16-byte aligned\n");
        std::exit(1);
    }
    const void* const scatter =
        ::strata::ace::detail::lookup_cached("scatter_rows_kernel", ::strata::ace::detail::join_keys());
    ::strata::rt::launch_kernel(::strata::ace::kref(scatter), ::strata::rt::to_dim3((unsigned) n),
                                ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream) stream,
                                src, dst, rows, (long long) n, (long long) width);
    const void* const signal =
        ::strata::ace::detail::lookup_cached("scatter_signal_kernel", ::strata::ace::detail::join_keys());
    ::strata::rt::launch_kernel(::strata::ace::kref(signal), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((1)),
                                (size_t)(0), (::strata::rt::Stream) stream,
                                d_done_ptr, (unsigned int) val, d_blocks_finished, d_flag_ptr, (unsigned int) flag_val);
}
void scatter_rows_and_signal_fixed_f32(const float* src, float* dst, const int32_t* rows,
                                       const int32_t* d_count, int64_t cap_entries, int64_t width,
                                       int* d_blocks_finished, void* stream,
                                       uint32_t* d_flag_ptr, uint32_t flag_val) {
    if (cap_entries <= 0) return;
    if ((width & 3) != 0 || ((uintptr_t) dst & 15) != 0 || ((uintptr_t) src & 15) != 0) {
        std::fprintf(stderr, "scatter_rows_and_signal_fixed_f32: alignment error\n");
        std::exit(1);
    }
    const void* const scatter =
        ::strata::ace::detail::lookup_cached("scatter_rows_fixed_kernel", ::strata::ace::detail::join_keys());
    ::strata::rt::launch_kernel(::strata::ace::kref(scatter), ::strata::rt::to_dim3((unsigned) cap_entries),
                                ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream) stream,
                                src, dst, rows, d_count, (long long) cap_entries, (long long) width);
    if (d_flag_ptr != nullptr || d_blocks_finished != nullptr) {
        const void* const signal =
            ::strata::ace::detail::lookup_cached("scatter_signal_kernel", ::strata::ace::detail::join_keys());
        ::strata::rt::launch_kernel(::strata::ace::kref(signal), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((1)),
                                    (size_t)(0), (::strata::rt::Stream) stream,
                                    (uint32_t*) nullptr, 0u, d_blocks_finished, d_flag_ptr, (unsigned int) flag_val);
    }
}
void peer_plan(const int32_t* ids, int n, int k, const int32_t* res, int n_expert,
               const uint8_t* cache_base, const unsigned long long* slot_off, long long blob,
               unsigned long long* grp_ptr, int32_t* grp_start, int32_t* grp_count,
               int32_t* grp_dst, int32_t* grp_tok, int32_t* grp_out_row, void* stream) {
    if (n > 256) {   // the caller bounds n by a window's rows x top-10 (at most 160)
        std::fprintf(stderr, "peer_plan: %d entries, at most 256\n", n);
        std::exit(1);
    }
    const void* const kernel =
        ::strata::ace::detail::lookup_cached("peer_plan_kernel", ::strata::ace::detail::join_keys());
    const unsigned block = n > 128 ? 256u : 128u;
    ::strata::rt::launch_kernel(::strata::ace::kref(kernel), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3(block),
                                (size_t)(0), (::strata::rt::Stream) stream,
                                ids, n, k, res, n_expert, (const unsigned char*) cache_base, slot_off, (long long) blob,
                                grp_ptr, grp_start, grp_count, grp_dst, grp_tok, grp_out_row);
}
void copy_rows_from_mapped(float* dst, const float* src, int64_t rows, int64_t width, const int32_t* hit_rows,
                           const int32_t* count, void* stream) {
    if (rows <= 0) return;
    if ((width & 3) != 0 || ((uintptr_t) dst & 15) != 0 || ((uintptr_t) src & 15) != 0) {
        std::fprintf(stderr, "copy_rows_from_mapped: width must be a multiple of 4 and both pointers 16-byte aligned\n");
        std::exit(1);
    }
    const void* const kernel =
        ::strata::ace::detail::lookup_cached("copy_rows_from_mapped_kernel", ::strata::ace::detail::join_keys());
    ::strata::rt::launch_kernel(::strata::ace::kref(kernel), ::strata::rt::to_dim3((unsigned) rows),
                                ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream) stream,
                                dst, src, (long long) width, hit_rows, count,
                                (const uint32_t*) nullptr, (unsigned int) 0);
}
void copy_rows_from_mapped_after(const uint32_t* flag, uint32_t value, float* dst, const float* src, int64_t rows,
                                 int64_t width, const int32_t* hit_rows, const int32_t* count, void* stream) {
    if (rows <= 0) return;
    if ((width & 3) != 0 || ((uintptr_t) dst & 15) != 0 || ((uintptr_t) src & 15) != 0) {
        std::fprintf(stderr, "copy_rows_from_mapped_after: width must be a multiple of 4 and both pointers 16-byte aligned\n");
        std::exit(1);
    }
    const void* const kernel =
        ::strata::ace::detail::lookup_cached("copy_rows_from_mapped_kernel", ::strata::ace::detail::join_keys());
    ::strata::rt::launch_kernel(::strata::ace::kref(kernel), ::strata::rt::to_dim3((unsigned) rows),
                                ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream) stream,
                                dst, src, (long long) width, hit_rows, count, flag, (unsigned int) value);
}
void copy_from_mapped(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    if ((n & 3) != 0 || ((uintptr_t) dst & 15) != 0 || ((uintptr_t) src & 15) != 0) {
        std::fprintf(stderr, "copy_from_mapped: n must be a multiple of 4 and both pointers 16-byte aligned\n");
        std::exit(1);
    }
    const int64_t n4 = n / 4;
    const int blocks = (int) ((n4 + 255) / 256 < 64 ? (n4 + 255) / 256 : 64);
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_copy_from_mapped_kernel_v0), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), (float4*) dst, (const volatile float4*) src, n4);
    check_launch("copy_from_mapped");
}

// The fence after the doorbell's ring: 0.2.x HIP only (#697: on RDNA4 the volatile store alone can sit in L2 until the stream syncs).
// STRATA_PEER_AUTONOMOUS (the second card polls this word over PCIe) wants it on CUDA too; every other CUDA run keeps the kernel it had.
static int doorbell_fence_after() {
    return 1;
}







// #649 (HIP, STRATA_DOORBELL_STORE=1): the same publish, but the ring is STORED (the step's own number, known at
// capture) instead of read-modify-written over PCIe - one store, no read of host memory from the GPU.


void doorbell_publish_value(const float* x, const int32_t* ids, const float* weights, int64_t n, int64_t k,
                            float* x_out, int32_t* ids_out, float* weights_out, uint32_t* d_seq, uint32_t value,
                            void* stream) {
    if (k > 1024) { std::fprintf(stderr, "doorbell_publish: k too large\n"); std::exit(1); }
    const void* const kernel =
        ::strata::ace::detail::lookup_cached("doorbell_publish_value_kernel", ::strata::ace::detail::join_keys());
    ::strata::rt::launch_kernel(::strata::ace::kref(kernel), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((1024)),
                                (size_t)(0), (::strata::rt::Stream) stream,
                                x, ids, weights, (int) n, (int) k, x_out, ids_out, weights_out, d_seq,
                                (unsigned int) value);
}

void doorbell_publish(const float* x, const int32_t* ids, const float* weights, int64_t n, int64_t k, float* x_out,
                      int32_t* ids_out, float* weights_out, uint32_t* d_seq, void* stream) {
    if (k > 1024) { std::fprintf(stderr, "doorbell_publish: k too large\n"); std::exit(1); }
    const void* const kernel =
        ::strata::ace::detail::lookup_cached("doorbell_publish_kernel", ::strata::ace::detail::join_keys());
    ::strata::rt::launch_kernel(::strata::ace::kref(kernel), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((1024)),
                                (size_t)(0), (::strata::rt::Stream) stream,
                                x, ids, weights, (int) n, (int) k, x_out, ids_out, weights_out, d_seq,
                                (int) doorbell_fence_after());
    check_launch("doorbell_publish");
}

void doorbell_publish_res(const float* x, const int32_t* ids, const int32_t* d_res, int n_expert, int64_t n, int64_t k,
                          float* x_out, int32_t* ids_out, uint32_t* d_seq, void* stream) {
    if (k > 1024) { std::fprintf(stderr, "doorbell_publish_res: k too large\n"); std::exit(1); }
    const void* const kernel =
        ::strata::ace::detail::lookup_cached("doorbell_publish_res_kernel", ::strata::ace::detail::join_keys());
    ::strata::rt::launch_kernel(::strata::ace::kref(kernel), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((1024)),
                                (size_t)(0), (::strata::rt::Stream) stream,
                                x, ids, d_res, n_expert, (int) n, (int) k, x_out, ids_out, d_seq,
                                (int) doorbell_fence_after());
    check_launch("doorbell_publish_res");
}

void doorbell_publish_skip(const float* x, const int32_t* ids, int64_t n, int64_t k,
                           float* x_out, int32_t* ids_out, uint32_t* d_seq,
                           const uint32_t* skip, uint32_t ring, void* stream) {
    if (k > 1024) { std::fprintf(stderr, "doorbell_publish_skip: k too large\n"); std::exit(1); }
    const void* const kernel =
        ::strata::ace::detail::lookup_cached("doorbell_publish_skip_kernel", ::strata::ace::detail::join_keys());
    ::strata::rt::launch_kernel(::strata::ace::kref(kernel), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((1024)),
                                (size_t)(0), (::strata::rt::Stream) stream,
                                x, ids, (int) n, (int) k, x_out, ids_out, d_seq, skip, ring,
                                (int) doorbell_fence_after());
    check_launch("doorbell_publish_skip");
}



struct MappedCopies {
    MappedCopy c[8];
};



void copy_i32_from_mapped(int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    if (n <= 0) return;
    const unsigned bx = (unsigned) ((n + 127) / 128 < 64 ? (n + 127) / 128 : 64);
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_copy_i32_from_mapped_kernel_v0), ::strata::rt::to_dim3((bx < 1 ? 1 : bx)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), dst, (const volatile int32_t*) src, n);
    check_launch("copy_i32_from_mapped");
}

void copy_from_mapped_multi(const MappedCopy* copies, int n, void* stream) {
    if (n <= 0) return;
    if (n > 8) { std::fprintf(stderr, "copy_from_mapped_multi: at most 8 copies\n"); std::exit(1); }
    const char* e = std::getenv("STRATA_MTP_MULTI_COPY");
    const bool multi_on = e == nullptr || e[0] != '0';
    if (!multi_on) {
        for (int i = 0; i < n; ++i) {
            const MappedCopy& c = copies[i];
            if (c.words > 1024 && (c.words & 3) == 0 && ((uintptr_t) c.dst & 15) == 0 && ((uintptr_t) c.src & 15) == 0)
                copy_from_mapped((float*) c.dst, (const float*) c.src, c.words, stream);
            else
                copy_i32_from_mapped((int32_t*) c.dst, (const int32_t*) c.src, c.words, stream);
        }
        return;
    }
    MappedCopies a{};
    int64_t most = 0;
    for (int i = 0; i < n; ++i) {
        a.c[i] = copies[i];
        most = copies[i].words > most ? copies[i].words : most;
    }
    const int64_t units = (most + 3) / 4;
    const unsigned bx = (unsigned) ((units + 255) / 256 < 32 ? (units + 255) / 256 : 32);
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_copy_from_mapped_multi_kernel_v0), ::strata::rt::to_dim3((strata::rt::Dim3(bx < 1 ? 1 : bx, (unsigned) n))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), a);
    check_launch("copy_from_mapped_multi");
}



void gather_rows_indirect_f32(const float* const* src_ptrs_d, float* dst, int n_rows, int64_t row_floats,
                              void* stream) {
    if (n_rows <= 0 || row_floats <= 0) return;
    const int64_t units = (row_floats & 3) == 0 ? (row_floats >> 2) : row_floats;
    const unsigned bx = (unsigned) ((units + 255) / 256 < 64 ? (units + 255) / 256 : 64);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gather_rows_indirect_f32_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(bx < 1 ? 1 : bx, (unsigned) n_rows))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), src_ptrs_d, dst, row_floats);
    check_launch("gather_rows_indirect_f32");
}

void doorbell_ring(uint32_t* d_seq, void* stream) {
    if (d_seq == nullptr) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("doorbell_ring_kernel"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((1)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), d_seq);
    check_launch("doorbell_ring");
    sync_if_needed(stream, "doorbell_ring");
}

void rms_norm_weighted(float* x, const float* w, int64_t rows, int64_t cols, float eps, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    // 4 warps per block, so a row count that is not a multiple of 4 wastes at most 3 warps rather than
    // launching a block per row for a 2-row call.
    const unsigned warps_per_block = 4;
    const unsigned grid = (unsigned) ((rows + warps_per_block - 1) / warps_per_block);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("rms_norm_weighted_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((warps_per_block * 32)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x, w, rows, cols, eps);
    check_launch("rms_norm_weighted");
    sync_if_needed(stream, "rms_norm_weighted");
}

}  // namespace strata::kernels
