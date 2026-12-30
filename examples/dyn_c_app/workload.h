#ifndef DYN_C_APP_WORKLOAD_H
#define DYN_C_APP_WORKLOAD_H

#ifdef __linux__
typedef unsigned long size_t;
typedef unsigned int uint32_t;
typedef unsigned long uint64_t;
typedef long int64_t;
struct timespec {
    int64_t tv_sec;
    int64_t tv_nsec;
};
#define CLOCK_MONOTONIC 1
#define NULL ((void *)0)

extern void *malloc(size_t n);
extern void *calloc(size_t count, size_t size);
extern void free(void *p);
extern void *memcpy(void *dst, const void *src, size_t n);
extern void *memset(void *dst, int c, size_t n);
extern int memcmp(const void *a, const void *b, size_t n);
extern size_t strlen(const char *s);
extern char *strstr(const char *hay, const char *needle);
extern int snprintf(char *dst, size_t size, const char *fmt, ...);
extern int printf(const char *fmt, ...);
extern double sin(double x);
extern double cos(double x);
extern double atan2(double y, double x);
extern double pow(double x, double y);
extern double sqrt(double x);
extern double fmod(double x, double y);
extern int clock_gettime(int clk_id, struct timespec *tp);
extern void exit(int code);
#else
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#endif

uint32_t bench_memstr(void);
uint32_t bench_trigwave(void);
uint32_t bench_vtable2(void);
uint32_t bench_vtable4(void);

#endif
