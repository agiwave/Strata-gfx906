#pragma once
#include <cstdint>
typedef unsigned long aio_context_t;
#define IOCB_CMD_PREAD 0
struct iocb {
    uint64_t aio_data;
    uint32_t aio_lio_opcode;
    uint32_t aio_fildes;
    uint64_t aio_buf;
    uint64_t aio_nbytes;
    int64_t aio_offset;
    uint64_t aio_reserved2;
    uint32_t aio_flags;
    uint32_t aio_resfd;
};
struct io_event { uint64_t data; uint64_t obj; int64_t res; int64_t res2; };
