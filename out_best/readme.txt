Model file: model.json
- Control points stored as a ny x nx list in row-major order (q along y, p along x).
- knots_u / knots_v are B-spline knot vectors (open-uniform or quantile-based).
- Degrees: kx, ky. Regularization: reg, lambda. robust/density flags.
- min/max of x,y map [0,1]x[0,1] to original coordinates.
