#ifndef _JANUS_LINUX_STDLIB_H
#define _JANUS_LINUX_STDLIB_H

#include <stddef.h>

extern void *malloc(size_t size);
extern void *calloc(size_t nmemb, size_t size);
extern void *realloc(void *ptr, size_t size);
extern void free(void *ptr);
extern double strtod(const char *nptr, char **endptr);
extern long strtol(const char *nptr, char **endptr, int base);
extern unsigned long strtoul(const char *nptr, char **endptr, int base);
extern int atoi(const char *nptr);
extern long atol(const char *nptr);
extern int abs(int j);
extern long labs(long j);
extern void exit(int status);
extern void abort(void);

#endif
