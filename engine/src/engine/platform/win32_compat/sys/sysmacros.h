#pragma once
#ifndef major
#define major(dev) (unsigned int)(((dev) >> 8) & 0xfff)
#define minor(dev) (unsigned int)(((dev) & 0xff) | (((dev) >> 12) & 0xfff00))
#define makedev(ma, mi) (((ma) << 8) | ((mi) & 0xff) | (((mi) & ~0xffu) << 12))
#endif
