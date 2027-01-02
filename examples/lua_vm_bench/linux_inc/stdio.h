#ifndef _JANUS_LINUX_STDIO_H
#define _JANUS_LINUX_STDIO_H
#include <stddef.h>
#include <stdarg.h>

typedef struct _IO_FILE FILE;
extern FILE *stdin;
extern FILE *stdout;
extern FILE *stderr;

#define EOF (-1)
#define BUFSIZ 8192
#define SEEK_SET 0
#define SEEK_CUR 1
#define SEEK_END 2

extern int printf(const char *fmt, ...);
extern int fprintf(FILE *stream, const char *fmt, ...);
extern int sprintf(char *str, const char *fmt, ...);
extern int snprintf(char *str, size_t size, const char *fmt, ...);
extern int vsnprintf(char *str, size_t size, const char *fmt, va_list ap);
extern int sscanf(const char *str, const char *fmt, ...);
extern int puts(const char *s);
extern int putchar(int c);
extern int fputc(int c, FILE *stream);
extern int fputs(const char *s, FILE *stream);
extern size_t fwrite(const void *ptr, size_t size, size_t nmemb, FILE *stream);
extern size_t fread(void *ptr, size_t size, size_t nmemb, FILE *stream);
extern char *fgets(char *s, int size, FILE *stream);
extern int getc(FILE *stream);
extern int ungetc(int c, FILE *stream);
extern int feof(FILE *stream);
extern int ferror(FILE *stream);
extern int fflush(FILE *stream);
extern FILE *fopen(const char *pathname, const char *mode);
extern FILE *freopen(const char *pathname, const char *mode, FILE *stream);
extern int fclose(FILE *stream);
#endif
