#pragma once
struct statfs { long f_type; long f_bsize; long f_blocks; long f_bfree; long f_bavail; };
extern "C" int fstatfs(int fd, struct statfs* buf);
