#ifndef _JANUS_LINUX_STDLIB_H
#define _JANUS_LINUX_STDLIB_H
#include <stddef.h>

#define EXIT_SUCCESS 0
#define EXIT_FAILURE 1
#define RAND_MAX 2147483647

extern void *malloc(size_t size);
extern void *calloc(size_t nmemb, size_t size);
extern void *realloc(void *ptr, size_t size);
extern void free(void *ptr);
extern double strtod(const char *nptr, char **endptr);
extern long strtol(const char *nptr, char **endptr, int base);
extern unsigned long strtoul(const char *nptr, char **endptr, int base);
extern long long strtoll(const char *nptr, char **endptr, int base);
extern unsigned long long strtoull(const char *nptr, char **endptr, int base);
extern int atoi(const char *nptr);
extern long atol(const char *nptr);
extern int abs(int j);
extern long labs(long j);
extern int rand(void);
extern void srand(unsigned int seed);
extern void qsort(void *base, size_t nmemb, size_t size, int (*compar)(const void *, const void *));
extern char *getenv(const char *name);
extern void exit(int status) __attribute__((noreturn));
extern void abort(void) __attribute__((noreturn));
#endif
