Verbatim copy of SciPy 1.17.1 `scipy/integrate/src/{zvode.c,zvode.h,blaslapack_declarations.h}`
(BSD-3-Clause, see LICENSE.txt) -- the ZVODE that `scipy.integrate.ode('zvode')`, and so
QuTiP's default `sesolve` method "adams", runs. `shim.c` only allocates the state struct
and forwards the call exactly as SciPy's `_dzvodemodule.c` does.
