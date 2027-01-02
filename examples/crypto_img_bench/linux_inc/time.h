#ifndef _JANUS_LINUX_TIME_H
#define _JANUS_LINUX_TIME_H

#include <stdint.h>

struct timespec {
    int64_t tv_sec;
    int64_t tv_nsec;
};

#define CLOCK_MONOTONIC 1

extern int clock_gettime(int clk_id, struct timespec *tp);

#endif
