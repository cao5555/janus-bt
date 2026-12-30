#ifndef JANUS_REAL_ELF_SUITE_H
#define JANUS_REAL_ELF_SUITE_H

#ifdef __linux__
typedef unsigned char uint8_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long int64_t;
typedef unsigned long uint64_t;
typedef unsigned long size_t;
struct timespec {
    int64_t tv_sec;
    int64_t tv_nsec;
};
#define CLOCK_MONOTONIC 1
#define NULL ((void *)0)

extern void *malloc(size_t n);
extern void *calloc(size_t count, size_t size);
extern void *realloc(void *p, size_t n);
extern void free(void *p);
extern void *memcpy(void *dst, const void *src, size_t n);
extern void *memmove(void *dst, const void *src, size_t n);
extern void *memset(void *dst, int c, size_t n);
extern int memcmp(const void *a, const void *b, size_t n);
extern size_t strlen(const char *s);
extern int strcmp(const char *a, const char *b);
extern int strncmp(const char *a, const char *b, size_t n);
extern char *strcpy(char *dst, const char *src);
extern char *strncpy(char *dst, const char *src, size_t n);
extern char *strcat(char *dst, const char *src);
extern char *strncat(char *dst, const char *src, size_t n);
extern char *strdup(const char *s);
extern char *strchr(const char *s, int c);
extern char *strstr(const char *hay, const char *needle);
extern long strtol(const char *s, char **endp, int base);
extern unsigned long strtoul(const char *s, char **endp, int base);
extern double strtod(const char *s, char **endp);
extern int snprintf(char *dst, size_t size, const char *fmt, ...);
extern int printf(const char *fmt, ...);
extern int clock_gettime(int clk_id, struct timespec *tp);
extern void exit(int code);
#else
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#endif

uint32_t bench_lz_crc32(void);
uint32_t bench_bytecode_vm(void);
uint32_t bench_btree_kv(void);
uint32_t bench_json_parse(void);

#endif
