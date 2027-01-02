#ifndef _JANUS_LINUX_SIGNAL_H
#define _JANUS_LINUX_SIGNAL_H
typedef int sig_atomic_t;
typedef void (*__sighandler_t)(int);
#define SIGINT 2
#define SIG_DFL ((__sighandler_t)0)
extern __sighandler_t signal(int signum, __sighandler_t handler);
#endif
