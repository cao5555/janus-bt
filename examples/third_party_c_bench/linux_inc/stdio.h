#ifndef _JANUS_LINUX_STDIO_H
#define _JANUS_LINUX_STDIO_H

#include <stddef.h>

typedef struct _IO_FILE FILE;
extern FILE *stdout;
extern FILE *stderr;

extern int printf(const char *fmt, ...);
extern int fprintf(FILE *stream, const char *fmt, ...);
extern int sprintf(char *str, const char *fmt, ...);
extern int snprintf(char *str, size_t size, const char *fmt, ...);
extern int sscanf(const char *str, const char *fmt, ...);
extern int puts(const char *s);
extern int putchar(int c);
extern int fflush(FILE *stream);

#endif
