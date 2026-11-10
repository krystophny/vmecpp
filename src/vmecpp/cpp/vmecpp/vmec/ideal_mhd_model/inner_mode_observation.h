// SPDX-License-Identifier: MIT
// Scratch observer for the fixed retained-timeline causal question.
#ifndef VMECPP_VMEC_IDEAL_MHD_MODEL_INNER_MODE_OBSERVATION_H_
#define VMECPP_VMEC_IDEAL_MHD_MODEL_INNER_MODE_OBSERVATION_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <ostream>
#include <span>

#include "vmecpp/common/flow_control/flow_control.h"
#include "vmecpp/vmec/fourier_coefficients/fourier_coefficients.h"

namespace vmecpp::detail {

// Values keep GetXcElement's native order: R cc/ss/sc/cs,
// Z sc/cs/cc/ss and lambda sc/cs/cc/ss. Inactive parity slots stay absent.
struct InnerModeObservation {
  const char* stage = nullptr;
  int j = 0;
  int m = 0;
  std::array<bool, 12> active{};
  std::array<double, 12> values{};
  double scalxc = 0.0;
  double phip_f = 0.0;
  double lamscale = 0.0;
  bool has_rz_matrix = false;
  std::array<double, 6> rz_matrix{};  // ar, dr, br, az, dz, bz
  bool has_lambda_preconditioner = false;
  double lambda_preconditioner = 0.0;
};

// Each radial owner has its own fixed storage. Only the existing master-thread
// iteration handoff emits it, after the native worker barrier.
class InnerModeTrace {
 public:
  void Reset(bool enabled, int iteration, int multigrid_step, int thread_id,
             int ns, int nfp, int mpol_geometry, int ntor_geometry,
             int restart_reason, int jacobian_resets,
             bool vacuum_pressure_active) {
    enabled_ = enabled;
    count_ = 0;
    overflow_ = false;
    update_seen_ = false;
    iteration_ = iteration;
    multigrid_step_ = multigrid_step;
    thread_id_ = thread_id;
    ns_ = ns;
    nfp_ = nfp;
    mpol_geometry_ = mpol_geometry;
    ntor_geometry_ = ntor_geometry;
    restart_reason_before_ = restart_reason;
    jacobian_resets_before_ = jacobian_resets;
    vacuum_pressure_active_ = vacuum_pressure_active;
    force_requested_restart_ = false;
    last_preconditioner_update_ = -1;
    prior_damping_valid_ = false;
    prior_fsq_ = 0.0;
    prior_inv_tau_.fill(0.0);
    inv_tau_.fill(0.0);
  }

  void ForceResult(bool requested_restart, int last_preconditioner_update) {
    if (!enabled_) return;
    force_requested_restart_ = requested_restart;
    last_preconditioner_update_ = last_preconditioner_update;
  }

  void PriorDamping(double fsq, const Eigen::VectorXd& inv_tau, bool valid) {
    if (!enabled_ || !valid) return;
    prior_damping_valid_ = true;
    prior_fsq_ = fsq;
    for (int k = 0; k < 10; ++k) prior_inv_tau_[k] = inv_tau[k];
  }

  void Damping(double time_step, double otav, double dtau, double b1,
               double fac, const Eigen::VectorXd& inv_tau) {
    if (!enabled_) return;
    update_seen_ = true;
    time_step_ = time_step;
    otav_ = otav;
    dtau_ = dtau;
    b1_ = b1;
    fac_ = fac;
    for (int k = 0; k < 10; ++k) inv_tau_[k] = inv_tau[k];
  }

  void Capture(const char* stage, const FourierCoeffs& coefficients,
               const RadialPartitioning& radial, const Sizes& sizes,
               const Eigen::VectorXd& scalxc, const Eigen::VectorXd& phip_f,
               double lamscale, std::span<const double> ar = {},
               std::span<const double> dr = {}, std::span<const double> br = {},
               std::span<const double> az = {}, std::span<const double> dz = {},
               std::span<const double> bz = {},
               std::span<const double> lambda_preconditioner = {}) {
    if (!enabled_ || sizes.ntor < 2) return;
    for (int j = 1; j <= 2; ++j) {
      // Owned interior full-grid rows only, never satellites or the LCFS.
      if (j < radial.nsMinF || j >= radial.nsMaxF || j >= ns_ - 1) continue;
      for (int m = 5; m <= 8 && m < sizes.mpol; ++m) {
        if (count_ == rows_.size()) {
          overflow_ = true;
          return;
        }
        InnerModeObservation row{};
        row.stage = stage;
        row.j = j;
        row.m = m;
        row.scalxc = scalxc[(j - radial.nsMinF1) * 2 + m % 2];
        row.phip_f = phip_f[j - radial.nsMinF1];
        row.lamscale = lamscale;
        const int index =
            ((j - radial.nsMinF) * sizes.mpol + m) * (sizes.ntor + 1) + 2;
        if (!ar.empty()) {
          row.has_rz_matrix = true;
          row.rz_matrix = {ar[index], dr[index], br[index],
                           az[index], dz[index], bz[index]};
        }
        if (!lambda_preconditioner.empty()) {
          row.has_lambda_preconditioner = true;
          row.lambda_preconditioner = lambda_preconditioner[index];
        }
        for (int quantity = 0; quantity < 3; ++quantity) {
          for (int parity = 0; parity < sizes.num_basis; ++parity) {
            const int slot = quantity * 4 + parity;
            row.active[slot] = true;
            row.values[slot] =
                coefficients.GetXcElement(quantity, parity, j, 2, m);
          }
        }
        rows_[count_++] = row;
      }
    }
  }

  void Emit(std::ostream& m_stream, const FlowControl& flow,
            std::int64_t force_evaluation_count) {
    if (!enabled_) return;
    const auto old_flags = m_stream.flags();
    const auto old_precision = m_stream.precision();
    m_stream << std::noboolalpha << std::dec << std::hexfloat;
    m_stream << "VMEC_INNER_TRACE_V1 " << iteration_ << ' ' << multigrid_step_
             << ' ' << thread_id_ << ' ' << ns_ << ' ' << nfp_ << ' '
             << mpol_geometry_ << ' ' << ntor_geometry_ << ' '
             << restart_reason_before_ << ' '
             << static_cast<int>(flow.restart_reason) << ' '
             << jacobian_resets_before_ << ' ' << flow.ijacob << ' '
             << force_evaluation_count << ' ' << vacuum_pressure_active_ << ' '
             << force_requested_restart_ << ' ' << last_preconditioner_update_
             << ' ' << update_seen_ << ' ' << prior_damping_valid_ << ' '
             << prior_fsq_ << ' ' << flow.fsqr << ' ' << flow.fsqz << ' '
             << flow.fsql << ' ' << flow.ftolv << ' '
             << (update_seen_ ? flow.fsqr1 : 0.0) << ' '
             << (update_seen_ ? flow.fsqz1 : 0.0) << ' '
             << (update_seen_ ? flow.fsql1 : 0.0);
    if (update_seen_) {
      m_stream << ' ' << time_step_ << ' ' << otav_ << ' ' << dtau_ << ' '
               << b1_ << ' ' << fac_;
    }
    for (double value : prior_inv_tau_) m_stream << ' ' << value;
    for (double value : inv_tau_) m_stream << ' ' << value;
    m_stream << '\n';
    for (std::size_t k = 0; k < count_; ++k) {
      const auto& row = rows_[k];
      m_stream << "VMEC_INNER_ROW_V1 " << iteration_ << ' ' << thread_id_ << ' '
               << row.stage << ' ' << row.j << ' ' << row.m << " 2 "
               << row.scalxc << ' ' << row.phip_f << ' ' << row.lamscale;
      for (int slot = 0; slot < 12; ++slot) {
        m_stream << ' ' << row.active[slot] << ' ' << row.values[slot];
      }
      m_stream << ' ' << row.has_rz_matrix;
      for (double value : row.rz_matrix) m_stream << ' ' << value;
      m_stream << ' ' << row.has_lambda_preconditioner << ' '
               << row.lambda_preconditioner << '\n';
    }
    m_stream << "VMEC_INNER_END_V1 " << iteration_ << ' ' << thread_id_ << ' '
             << count_ << ' ' << overflow_ << '\n';
    m_stream.flags(old_flags);
    m_stream.precision(old_precision);
    m_stream.flush();
    enabled_ = false;
  }

 private:
  bool enabled_ = false;
  bool overflow_ = false;
  bool update_seen_ = false;
  bool prior_damping_valid_ = false;
  bool vacuum_pressure_active_ = false;
  bool force_requested_restart_ = false;
  int last_preconditioner_update_ = -1;
  std::size_t count_ = 0;
  std::array<InnerModeObservation, 128> rows_{};
  int iteration_ = 0;
  int multigrid_step_ = 0;
  int thread_id_ = 0;
  int ns_ = 0;
  int nfp_ = 0;
  int mpol_geometry_ = 0;
  int ntor_geometry_ = 0;
  int restart_reason_before_ = 0;
  int jacobian_resets_before_ = 0;
  double prior_fsq_ = 0.0;
  double time_step_ = 0.0;
  double otav_ = 0.0;
  double dtau_ = 0.0;
  double b1_ = 0.0;
  double fac_ = 0.0;
  std::array<double, 10> prior_inv_tau_{};
  std::array<double, 10> inv_tau_{};
};

}  // namespace vmecpp::detail

#endif  // VMECPP_VMEC_IDEAL_MHD_MODEL_INNER_MODE_OBSERVATION_H_
