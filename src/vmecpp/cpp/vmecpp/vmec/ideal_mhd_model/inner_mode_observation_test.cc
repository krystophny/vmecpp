// SPDX-License-Identifier: MIT
#include "vmecpp/vmec/ideal_mhd_model/inner_mode_observation.h"

#include <array>
#include <sstream>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "vmecpp/vmec/fourier_forces/fourier_forces.h"

namespace vmecpp {
namespace {

std::array<std::span<double>, 12> Slots(FourierForces& m_forces) {
  return {m_forces.frcc, m_forces.frss, m_forces.frsc, m_forces.frcs,
          m_forces.fzsc, m_forces.fzcs, m_forces.fzcc, m_forces.fzss,
          m_forces.flsc, m_forces.flcs, m_forces.flcc, m_forces.flss};
}

std::vector<std::string> Tokens(const std::string& line) {
  std::istringstream stream(line);
  std::vector<std::string> result;
  std::string token;
  while (stream >> token) result.push_back(token);
  return result;
}

TEST(InnerModeObservation, CapturesExactOwnedSlotsWithoutMutation) {
  constexpr int kNs = 6;
  constexpr int kMpol = 9;
  Sizes sizes(true, 3, kMpol, 2, 0, 10);
  RadialPartitioning radial;
  radial.adjustRadialPartitioning(1, 0, kNs, false, false);
  FourierForces forces(&sizes, &radial, kNs);
  std::array<std::vector<double>, 12> before;
  auto slots = Slots(forces);
  for (int slot = 0; slot < 12; ++slot) {
    for (std::size_t index = 0; index < slots[slot].size(); ++index) {
      slots[slot][index] = 10000 * slot + index;
    }
    before[slot] = {slots[slot].begin(), slots[slot].end()};
  }
  Eigen::VectorXd scalxc((radial.nsMaxF1 - radial.nsMinF1) * 2);
  Eigen::VectorXd phip_f(radial.nsMaxF1 - radial.nsMinF1);
  for (int j = radial.nsMinF1; j < radial.nsMaxF1; ++j) {
    scalxc[(j - radial.nsMinF1) * 2] = 2 * j + 1;
    scalxc[(j - radial.nsMinF1) * 2 + 1] = 2 * j + 2;
    phip_f[j - radial.nsMinF1] = j + 2;
  }
  detail::InnerModeTrace trace;
  trace.Reset(true, 7, 0, 0, kNs, 3, kMpol, 2, 1, 0, false);
  trace.Capture("assembled_fourier", forces, radial, sizes, scalxc, phip_f,
                3.0);
  FlowControl flow(false, 0.9, 1, 1);
  flow.fsql = flow.fsqr1 = flow.fsqz1 = flow.fsql1 = 0.0;
  std::ostringstream output;
  trace.Emit(output, flow, 7);
  std::istringstream lines(output.str());
  std::string line;
  int rows = 0;
  while (std::getline(lines, line)) {
    auto tokens = Tokens(line);
    if (tokens[0] != "VMEC_INNER_ROW_V1") continue;
    ASSERT_EQ(tokens.size(), 43);
    EXPECT_EQ(tokens[3], "assembled_fourier");
    const int j = std::stoi(tokens[4]);
    const int m = std::stoi(tokens[5]);
    EXPECT_GE(j, 1);
    EXPECT_LE(j, 2);
    EXPECT_GE(m, 5);
    EXPECT_LE(m, 8);
    EXPECT_EQ(tokens[6], "2");
    EXPECT_DOUBLE_EQ(std::stod(tokens[7]), 2 * j + 1 + m % 2);
    EXPECT_DOUBLE_EQ(std::stod(tokens[8]), j + 2);
    const int index = ((j - radial.nsMinF) * kMpol + m) * 3 + 2;
    for (int slot = 0; slot < 12; ++slot) {
      EXPECT_EQ(tokens[10 + slot * 2], "1");
      EXPECT_DOUBLE_EQ(std::stod(tokens[11 + slot * 2]), 10000 * slot + index);
    }
    ++rows;
  }
  EXPECT_EQ(rows, 8);
  for (int slot = 0; slot < 12; ++slot) {
    EXPECT_EQ(before[slot],
              (std::vector<double>{slots[slot].begin(), slots[slot].end()}));
  }
}

TEST(InnerModeObservation, OwnedRowsExcludeThreadSatellites) {
  constexpr int kNs = 7;
  Sizes sizes(false, 3, 9, 2, 0, 10);
  std::array<int, 3> observed{};
  for (int owner = 0; owner < 3; ++owner) {
    RadialPartitioning radial;
    radial.adjustRadialPartitioning(3, owner, kNs, false, false);
    FourierForces forces(&sizes, &radial, kNs);
    forces.setZero();
    Eigen::VectorXd scalxc =
        Eigen::VectorXd::Ones((radial.nsMaxF1 - radial.nsMinF1) * 2);
    Eigen::VectorXd phip_f =
        Eigen::VectorXd::Ones(radial.nsMaxF1 - radial.nsMinF1);
    detail::InnerModeTrace trace;
    trace.Reset(true, 3, 0, owner, kNs, 3, 9, 2, 1, 0, false);
    trace.Capture("owned_rows", forces, radial, sizes, scalxc, phip_f, 1.0);
    FlowControl flow(false, 0.9, 1, 1);
    flow.fsql = flow.fsqr1 = flow.fsqz1 = flow.fsql1 = 0.0;
    std::ostringstream output;
    trace.Emit(output, flow, 3);
    std::istringstream lines(output.str());
    std::string line;
    while (std::getline(lines, line)) {
      auto tokens = Tokens(line);
      if (tokens[0] != "VMEC_INNER_ROW_V1") continue;
      const int j = std::stoi(tokens[4]);
      ASSERT_GE(j, 1);
      ASSERT_LE(j, 2);
      EXPECT_GE(j, radial.nsMinF);
      EXPECT_LT(j, radial.nsMaxF);
      ++observed[j];
    }
  }
  EXPECT_EQ(observed[1], 4);
  EXPECT_EQ(observed[2], 4);
}

TEST(InnerModeObservation, DisabledIsSilentAndOverflowIsExplicit) {
  constexpr int kNs = 6;
  Sizes sizes(false, 3, 9, 2, 0, 10);
  RadialPartitioning radial;
  radial.adjustRadialPartitioning(1, 0, kNs, false, false);
  FourierForces forces(&sizes, &radial, kNs);
  forces.setZero();
  Eigen::VectorXd scalxc =
      Eigen::VectorXd::Ones((radial.nsMaxF1 - radial.nsMinF1) * 2);
  Eigen::VectorXd phip_f =
      Eigen::VectorXd::Ones(radial.nsMaxF1 - radial.nsMinF1);
  detail::InnerModeTrace trace;
  FlowControl flow(false, 0.9, 1, 1);
  flow.fsql = flow.fsqr1 = flow.fsqz1 = flow.fsql1 = 0.0;
  std::ostringstream output;
  trace.Reset(false, 9, 0, 0, kNs, 3, 9, 2, 1, 0, false);
  trace.Capture("disabled", forces, radial, sizes, scalxc, phip_f, 1.0);
  trace.Emit(output, flow, 9);
  EXPECT_TRUE(output.str().empty());
  trace.Reset(true, 9, 0, 0, kNs, 3, 9, 2, 1, 0, false);
  for (int pass = 0; pass < 17; ++pass) {
    trace.Capture("public_capacity_control", forces, radial, sizes, scalxc,
                  phip_f, 1.0);
  }
  trace.Emit(output, flow, 9);
  EXPECT_NE(output.str().find("VMEC_INNER_END_V1 9 0 128 1"),
            std::string::npos);
}

}  // namespace
}  // namespace vmecpp
