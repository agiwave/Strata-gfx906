float strata_ace_fadd_rn(float a, float b) {
#pragma clang fp contract(off)
    return a + b;
}
float strata_ace_fmul_rn(float a, float b) {
#pragma clang fp contract(off)
    return a * b;
}
float strata_ace_fmadd_rn(float a, float b, float c) {
#pragma clang fp contract(off)
    return fmaf(a, b, c);
}
