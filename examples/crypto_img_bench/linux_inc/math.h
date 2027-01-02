#ifndef _JANUS_LINUX_MATH_H
#define _JANUS_LINUX_MATH_H

extern double fabs(double x);
extern double floor(double x);
extern double ceil(double x);
extern double sqrt(double x);
extern double pow(double x, double y);
extern double fmod(double x, double y);
extern double sin(double x);
extern double cos(double x);
extern double tan(double x);
extern double atan2(double y, double x);
extern double exp(double x);
extern double log(double x);
extern double log2(double x);
extern double ldexp(double x, int exp);

#define NAN (__builtin_nanf(""))
#define INFINITY (__builtin_inff())
#define isnan(x) __builtin_isnan(x)
#define isinf(x) __builtin_isinf(x)

#endif
