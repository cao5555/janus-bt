#ifndef _JANUS_LINUX_LOCALE_H
#define _JANUS_LINUX_LOCALE_H
struct lconv {
    char *decimal_point;
};
extern struct lconv *localeconv(void);
extern char *setlocale(int category, const char *locale);
#define LC_ALL 6
#define LC_NUMERIC 1
#endif
