Model file: model.json
- Control points stored as a ny x nx list in row-major order (q along y, p along x).
- knots_u / knots_v are open-uniform B-spline knot vectors.
- Degrees: kx, ky. Regularization: reg, lambda.
- min/max of x,y used for mapping [0,1]x[0,1] -> original coordinates.
