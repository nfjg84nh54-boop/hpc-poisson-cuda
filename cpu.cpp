// Задача Дирихле для уравнения Пуассона -Δu = f в области D,
// метод фиктивных областей + метод сопряженных градиентов с диагональным
// предобуславливанием.
//
// Вариант 5: D - четырехугольник A(0,0), B(3,0), C(3,2), D(1,3);
// f(x,y) = 1, phi(x,y) = sin(x+y).
//
// -fopenmp и -DUSE_MPI независимо включают OpenMP и MPI.
// Запуск: ./prog M N [delta] [max_steps] [output_file]
// max_steps = 0 — до сходимости, иначе ровно max_steps итераций PCG.

#include "driver.hpp"

static int run_solver(bool, double begin, Result &res, const Grid &g,
                      std::vector<double> &w, double &center
#ifdef USE_MPI
                      , MPI_Comm cart, const int neighbors[4]
#endif
                      )
{
#ifdef USE_MPI
    const int xlo = neighbors[0], xhi = neighbors[1], ylo = neighbors[2], yhi = neighbors[3];
#endif
    const int M = g.M, N = g.N, nx = g.nx, ny = g.ny, ox = g.ox, oy = g.oy;
    const double h1 = g.h1, h2 = g.h2, ih1 = g.ih1, ih2 = g.ih2;
    const double inv_eps2 = g.inv_eps2, hh = g.hh, delta = res.delta;
    const int limit = res.limit, NY = ny + 2;
    const size_t SZ = size_t(nx + 2) * NY;
#define IDX(i, j) ((size_t)(i) * NY + (j))

    std::vector<double> Q(SZ, 0.0), Bv(SZ, 0.0), Dg(SZ, 1.0);
    w.assign(SZ, 0.0);
    std::vector<double> r(SZ, 0.0), z(SZ, 0.0), p(SZ, 0.0), Ap(SZ, 0.0);

#ifdef USE_MPI
    MPI_Datatype column;
    MPI_Type_vector(nx, 1, NY, MPI_DOUBLE, &column);
    MPI_Type_commit(&column);
    MPI_Barrier(cart);

#endif
    double *t = res.t;
    const double t_start = wtime();
    t[INIT] = t_start - begin;
    double mark = t_start;

    // Коэффициенты Q_ij, F_ij и правая часть B (с учетом граничных условий).
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 1; i <= nx; ++i) {
        const int gi = ox + i;
        double x = A1 + gi * h1;
        for (int j = 1; j <= ny; ++j) {
            const int gj = oy + j;
            double y = A2 + gj * h2;
            double cx = x, cy = y;
            double S = cell_area_in_D(x - 0.5 * h1, x + 0.5 * h1,
                                      y - 0.5 * h2, y + 0.5 * h2, &cx, &cy);
            double frac = S / hh;
            double F = frac > 0 ? frac * f_rhs(cx, cy) : 0.0;
            double q = (1.0 - frac) * inv_eps2;
            double v0 = phi(x, y);
            double b = F + q * v0;
            if (gi == 1)     b += ih1 * phi(A1, y);
            if (gi == M - 1) b += ih1 * phi(B1, y);
            if (gj == 1)     b += ih2 * phi(x, A2);
            if (gj == N - 1) b += ih2 * phi(x, B2);
            Q[IDX(i, j)] = q;
            Bv[IDX(i, j)] = b;
            Dg[IDX(i, j)] = 2.0 * ih1 + 2.0 * ih2 + q;
        }
    }

    t[COEFF] = wtime() - mark;
    mark = wtime();
    // w(0) = 0  =>  r(0) = B,  z(0) = D^{-1} r(0),  p(1) = z(0)
    double zr = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:zr)
#endif
    for (int i = 1; i <= nx; ++i)
        for (int j = 1; j <= ny; ++j) {
            size_t k = IDX(i, j);
            r[k] = Bv[k];
            z[k] = r[k] / Dg[k];
            p[k] = z[k];
            zr += z[k] * r[k];
        }
    t[START] = wtime() - mark;
#ifdef USE_MPI
    auto sum = [&](double *values, int count) {
        const double before = wtime();
        MPI_Allreduce(MPI_IN_PLACE, values, count, MPI_DOUBLE, MPI_SUM, cart);
        t[COLLECTIVE] += wtime() - before;
    };
    sum(&zr, 1);
#endif
    zr *= hh;

    const int max_iter = limit ? limit : (M - 1) * (N - 1);
    int iter = 0;
    double diff = 0.0;

    while (iter < max_iter) {
        ++iter;
#ifdef USE_MPI
        mark = wtime();
        // Пятиузловой шаблон требует только четыре грани, без углов.
        MPI_Sendrecv(&p[IDX(1, 1)], ny, MPI_DOUBLE, xlo, 0,
                     &p[IDX(nx + 1, 1)], ny, MPI_DOUBLE, xhi, 0, cart, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&p[IDX(nx, 1)], ny, MPI_DOUBLE, xhi, 1,
                     &p[IDX(0, 1)], ny, MPI_DOUBLE, xlo, 1, cart, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&p[IDX(1, 1)], 1, column, ylo, 2,
                     &p[IDX(1, ny + 1)], 1, column, yhi, 2, cart, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&p[IDX(1, ny)], 1, column, yhi, 3,
                     &p[IDX(1, 0)], 1, column, ylo, 3, cart, MPI_STATUS_IGNORE);
        t[HALO] += wtime() - mark;
#endif
        mark = wtime();
        // Ap = A p,  (Ap, p)
        double App = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:App)
#endif
        for (int i = 1; i <= nx; ++i)
            for (int j = 1; j <= ny; ++j) {
                size_t k = IDX(i, j);
                double v = -ih1 * (p[k + NY] - 2.0 * p[k] + p[k - NY])
                           - ih2 * (p[k + 1] - 2.0 * p[k] + p[k - 1])
                           + Q[k] * p[k];
                Ap[k] = v;
                App += v * p[k];
            }
        t[STENCIL] += wtime() - mark;
#ifdef USE_MPI
        sum(&App, 1);
#endif
        App *= hh;
        if (!(App > 0) || !std::isfinite(App) || !(zr > 0) || !std::isfinite(zr)) {
            diff = NAN;
            break;
        }
        const double alpha = zr / App;
        mark = wtime();

        // w += alpha p,  r -= alpha Ap,  z = D^{-1} r,  (z, r),  ||alpha p||
        double zr_new = 0.0, pp = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:zr_new, pp)
#endif
        for (int i = 1; i <= nx; ++i)
            for (int j = 1; j <= ny; ++j) {
                size_t k = IDX(i, j);
                w[k] += alpha * p[k];
                r[k] -= alpha * Ap[k];
                z[k] = r[k] / Dg[k];
                zr_new += z[k] * r[k];
                pp += p[k] * p[k];
            }
        t[UPDATE] += wtime() - mark;
#ifdef USE_MPI
        double sums[2] = {zr_new, pp};
        sum(sums, 2);
        zr_new = sums[0];
        pp = sums[1];
#endif
        zr_new *= hh;
        diff = std::fabs(alpha) * std::sqrt(pp * hh);  // ||w(k+1) - w(k)||_E
        if (!std::isfinite(zr_new)) diff = NAN;
        if (!std::isfinite(diff) || (!limit && diff < delta) || iter == max_iter) break;

        mark = wtime();

        const double beta = zr_new / zr;
        zr = zr_new;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 1; i <= nx; ++i)
            for (int j = 1; j <= ny; ++j) {
                size_t k = IDX(i, j);
                p[k] = z[k] + beta * p[k];
            }
        t[DIRECTION] += wtime() - mark;
    }

    res.finish_begin = wtime();
    t[SOLVE] = res.finish_begin - t_start;
    res.steps = iter;
    res.diff = diff;
    if (M % 2 == 0 && N % 2 == 0 && ox < M / 2 && M / 2 <= ox + nx &&
        oy < N / 2 && N / 2 <= oy + ny)
        center = w[IDX(M / 2 - ox, N / 2 - oy)];
#ifdef USE_MPI
    MPI_Type_free(&column);
#endif
    return !std::isfinite(diff) || (!limit && !(diff < delta));
}
