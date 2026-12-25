/* Thin wrapper so Rust never needs the layout of zvode_common_struct_t. Mirrors
 * scipy/integrate/_dzvodemodule.c: zero-initialised state, itol=1, iopt=1, no jac. */
#include <stdlib.h>
#include "zvode.h"

void* snail_zvode_new(void) { return calloc(1, sizeof(zvode_common_struct_t)); }
void snail_zvode_free(void* s) { free(s); }

void snail_zvode_call(void* s, zvode_func_t f, int neq, ZVODE_CPLX_TYPE* y, double* t,
                      double* tout, double* rtol, double* atol, int* itask, int* istate,
                      ZVODE_CPLX_TYPE* zwork, int lzw, double* rwork, int lrw, int* iwork,
                      int liw, int mf, ZVODE_CPLX_TYPE* rpar) {
    int iopt = 1;
    zvode((zvode_common_struct_t*)s, f, neq, y, t, tout, 1, rtol, atol, itask, istate, &iopt,
          zwork, lzw, rwork, lrw, iwork, liw, NULL, mf, rpar, NULL);
}
