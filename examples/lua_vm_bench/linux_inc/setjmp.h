#ifndef _JANUS_LINUX_SETJMP_H
#define _JANUS_LINUX_SETJMP_H
typedef long jmp_buf[8];
extern int setjmp(jmp_buf env);
extern void longjmp(jmp_buf env, int val) __attribute__((noreturn));
extern int _setjmp(jmp_buf env);
extern void _longjmp(jmp_buf env, int val) __attribute__((noreturn));
#endif
