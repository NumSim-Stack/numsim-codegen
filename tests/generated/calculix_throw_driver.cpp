// Exception boundary of the emitted CalculiX entry. LinearElasticThrow_ext.cpp is
// the real emitted plugin with the recipe call replaced by one that throws, so
// this exercises the extern "C" NCG_UMAT's own handler.

#include <gtest/gtest.h>

#include <array>

extern "C" void NCG_UMAT(
    char const *amat, int const *iel, int const *iint, int const *NPROPS,
    double const *MPROPS, double const *STRAN1, double const *STRAN0,
    double const *beta, double const *F0, double const *voj, double const *F1,
    double const *vj, int const *ithermal, double const *TEMP1,
    double const *DTIME, double const *time, double const *ttime,
    int const *icmd, int const *ielas, int const *mi, int const *NSTATV,
    double const *STATEV0, double *STATEV1, double *STRESS, double *DDSDDE,
    int const *iorien, double const *pgauss, double const *orab, double *PNEWDT,
    int const *ipkon, int size);

// ccx must get zeroed outputs and a cutback request, not a propagating exception
// (which would terminate the analysis from inside Fortran).
TEST(CalculiXThrow, ExceptionBecomesCutbackRequest) {
  std::array<double, 2> mprops{1.3, 0.7};
  std::array<double, 6> stran1{0.01, 0, 0, 0, 0, 0}, stran0{};
  // An initial stress must not leak into the zeroed outputs of a failed call.
  std::array<double, 6> beta{-1e-3, 2e-3, -3e-3, 4e-3, -5e-3, 6e-3};
  std::array<double, 6> stre;
  std::array<double, 21> stiff;
  stre.fill(7.0); // sentinels: must be overwritten with zeros
  stiff.fill(7.0);
  int iel = 1, iint = 1, kode = -102, icmd = 1, ielas = 0, mi = 1, nstatv = 0,
      iorien = 0, ipkon = 0, ithermal = 0;
  double f0[9] = {}, voj = 1.0, f1[9] = {}, vj = 1.0, temp1 = 0.0, dtime = 1.0,
         time_[2] = {}, ttime = 0.0, statev0 = 0.0, statev1 = 0.0, pgauss[3] = {},
         orab[7] = {}, pnewdt = 1.0;
  char amat[81] = "@LINEARELASTIC_NCG_UMAT";
  EXPECT_NO_THROW(NCG_UMAT(
      amat, &iel, &iint, &kode, mprops.data(), stran1.data(), stran0.data(),
      beta.data(), f0, &voj, f1, &vj, &ithermal, &temp1, &dtime, time_, &ttime,
      &icmd, &ielas, &mi, &nstatv, &statev0, &statev1, stre.data(),
      stiff.data(), &iorien, pgauss, orab, &pnewdt, &ipkon, 80));
  EXPECT_DOUBLE_EQ(pnewdt, 0.25);
  for (double const v : stre) EXPECT_EQ(v, 0.0);
  for (double const v : stiff) EXPECT_EQ(v, 0.0);
}
