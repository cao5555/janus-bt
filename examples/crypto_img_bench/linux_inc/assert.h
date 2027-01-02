#ifndef _JANUS_LINUX_ASSERT_H
#define _JANUS_LINUX_ASSERT_H

#ifdef NDEBUG
#define assert(expr) ((void)0)
#else
extern void abort(void);
#define assert(expr) ((expr) ? (void)0 : abort())
#endif

#endif
