/* Single-threaded FFTW3 specialisation for *unclosed* DNS.
 * Standalone native kernels avoid repeated allocation of padded arrays.
 * No fast-math, no unfiltered state is sent to an LES model.
 */
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

typedef double pair[2];
typedef struct fftw_plan_s *plan;
extern plan fftw_plan_dft_c2r_2d(int, int, pair *, double *, unsigned);
extern plan fftw_plan_dft_r2c_2d(int, int, double *, pair *, unsigned);
extern void fftw_execute_dft_c2r(plan, pair *, double *);
extern void fftw_execute_dft_r2c(plan, double *, pair *);
extern void fftw_destroy_plan(plan);
extern void *fftw_malloc(size_t);
extern void fftw_free(void *);

typedef struct {
    int n, h, m, started;
    double dt, drag, nu, norm;
    double *A, *B, *C;
    pair *s, *previous;
    plan forward, inverse;
} context;

void rollout_free(context *ctx) {
    if (!ctx) return;
    if (ctx->forward) fftw_destroy_plan(ctx->forward);
    if (ctx->inverse) fftw_destroy_plan(ctx->inverse);
    fftw_free(ctx->s);
    fftw_free(ctx->A);
    fftw_free(ctx->B);
    fftw_free(ctx->C);
    free(ctx->previous);
    free(ctx);
}

context *rollout_init(int n, double dt, double drag, double nu, int measure) {
    if (n < 16 || n%4 || n > 4096) return NULL;
    context *ctx = calloc(1, sizeof(context));
    if (!ctx) return NULL;
    const int m = n*3/2;
    ctx->n = n;
    ctx->h = n/2;
    ctx->m = m;
    ctx->dt = dt;
    ctx->drag = drag;
    ctx->nu = nu;
    ctx->norm = 1.0/(m*m);
    ctx->s = fftw_malloc((size_t)m*(m/2+1)*sizeof(pair));
    ctx->previous = calloc((size_t)n*(n/2+1), sizeof(pair));
    ctx->A = fftw_malloc((size_t)m*m*sizeof(double));
    ctx->B = fftw_malloc((size_t)m*m*sizeof(double));
    ctx->C = fftw_malloc((size_t)m*m*sizeof(double));
    if (!ctx->s || !ctx->previous || !ctx->A || !ctx->B || !ctx->C) {
        rollout_free(ctx);
        return NULL;
    }
    const unsigned flags = measure ? 0U : 64U;
    ctx->inverse = fftw_plan_dft_c2r_2d(m, m, ctx->s, ctx->A, flags);
    ctx->forward = fftw_plan_dft_r2c_2d(m, m, ctx->C, ctx->s, flags);
    if (!ctx->forward || !ctx->inverse) {
        rollout_free(ctx);
        return NULL;
    }
    return ctx;
}

static void field(context *ctx, const pair *restrict omega, double *out, int y, int psi) {
    const int n=ctx->n, m=ctx->m, h=ctx->h, l=m/2+1;
    /* The in-place input of a real inverse FFT may be destroyed. Reset only
       the part outside the active band. Nyquists are always zero. */
    memset(ctx->s+h*l, 0, (size_t)(m-2*h+1)*l*sizeof(pair));
    for (int i=1-h; i<h; ++i) {
        const pair *restrict row = omega+(i<0 ? i+n : i)*(h+1);
        pair *restrict buf = ctx->s+(i<0 ? i+m : i)*l;
        memset(buf+h, 0, (size_t)(l-h)*sizeof(pair));
        for (int j=0; j<h; ++j) {
            const double k = (double)(y ? i : j);
            const int q = i*i+j*j;
            const double c = psi ? k/(q ? q : 1) : k;
            buf[j][0] = -c*row[j][1];
            buf[j][1] = c*row[j][0];
        }
    }
    fftw_execute_dft_c2r(ctx->inverse, ctx->s, out);
}

void rollout_step(context *ctx, const pair *restrict w, pair *restrict next,
                  pair *restrict nonlinear, pair *restrict resolved, const pair *restrict force) {
    const int n=ctx->n, m=ctx->m, h=ctx->h, l=m/2+1;
    field(ctx, w, ctx->A, 0, 1);
    field(ctx, w, ctx->B, 1, 0);
    for (int t=0; t<m*m; ++t) ctx->C[t] = ctx->A[t]*ctx->B[t];
    field(ctx, w, ctx->A, 1, 1);
    field(ctx, w, ctx->B, 0, 0);
    for (int t=0; t<m*m; ++t) ctx->C[t] -= ctx->A[t]*ctx->B[t];
    fftw_execute_dft_r2c(ctx->forward, ctx->C, ctx->s);
    const double dt = ctx->dt;
    const double alpha = ctx->drag;
    const double nu = ctx->nu;
    for (int i=1-h; i<h; ++i) {
        const int start=(i<0 ? i+n : i)*(h+1);
        const pair *restrict buf=ctx->s+(i<0 ? i+m : i)*l;
        for (int j=0; j<h; ++j) {
            const int id=start+j, q=i*i+j*j;
            const double left = 1+dt*(alpha+.5*nu*q);
            const double right = 1-.5*dt*nu*q;
            for (int k=0; k<2; ++k) {
                const double a = q ? buf[j][k]*ctx->norm : 0.;
                const double adv = ctx->started ? 1.5*a-.5*ctx->previous[id][k] : a;
                next[id][k] = (right*w[id][k]+dt*(adv+force[id][k]))/left;
                nonlinear[id][k] = adv;
                resolved[id][k] = a;
                ctx->previous[id][k] = a;
            }
        }
    }
    ctx->started = 1;
}
