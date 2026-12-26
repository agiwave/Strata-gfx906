// include/strata/quant/tq_blocks.hpp - 宿主侧 trellis (APR) 量化块布局 ABI 镜像。
// 计算只在 ACE 内核（ace_kernels*.c）中执行；这里仅保留宿主读写张量所需的块尺寸/字段布局。
#pragma once
#include <cstdint>

#define QK_TQ2_T 128
#define QK_TQK 128
#define QK_TQP 128
#define TQ_STATE_BITS 15
#define TQ_STATE_MASK ((1u << TQ_STATE_BITS) - 1u)

typedef struct {
    uint16_t d;
    uint8_t  qs[QK_TQ2_T / 4];
} block_tq2_t;
static_assert(sizeof(block_tq2_t) == 34, "wrong tq2_t block size/padding");
typedef struct {
    uint16_t d;
    uint8_t  qs[4 * 6];
} block_tqk6;
static_assert(sizeof(block_tqk6) == 26, "wrong tqk6 block size/padding");
typedef struct {
    uint16_t d;
    uint8_t  qs[4 * 7];
} block_tqk7;
static_assert(sizeof(block_tqk7) == 30, "wrong tqk7 block size/padding");
typedef struct {
    uint16_t d;
    uint8_t  qs[8 * 5];
} block_tqp5;
static_assert(sizeof(block_tqp5) == 42, "wrong tqp5 block size/padding");
typedef struct {
    uint16_t d;
    uint8_t  qs[8 * 6];
} block_tqp6;
static_assert(sizeof(block_tqp6) == 50, "wrong tqp6 block size/padding");
typedef struct {
    uint16_t d;
    uint8_t  qs[8 * 7];
} block_tqp7;
static_assert(sizeof(block_tqp7) == 58, "wrong tqp7 block size/padding");
