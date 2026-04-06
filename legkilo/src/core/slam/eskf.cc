#include "core/slam/eskf.h"

#include <cmath>

#include "common/glog_utils.hpp"

namespace legkilo {

State::State() {
    rot_ = Mat3D::Identity();
    pos_ = Vec3D::Zero();
    vel_ = Vec3D::Zero();
    ba_ = Vec3D::Zero();
    bw_ = Vec3D::Zero();
    grav_ = Vec3D(0.0, 0.0, -9.81);
    imu_a_ = Vec3D::Zero();
    imu_w_ = Vec3D::Zero();
    bv_ = Vec3D::Zero();
    contact_ = Vec3D::Zero();
}

void State::operator+=(const StateVec& delta) {
    this->rot_ = this->rot_ * Exp(delta(0, 0), delta(1, 0), delta(2, 0));
    this->pos_ += delta.block<3, 1>(3, 0);
    this->vel_ += delta.block<3, 1>(6, 0);
    this->ba_ += delta.block<3, 1>(9, 0);
    this->bw_ += delta.block<3, 1>(12, 0);
    this->grav_ += delta.block<3, 1>(15, 0);
    this->imu_a_ += delta.block<3, 1>(18, 0);
    this->imu_w_ += delta.block<3, 1>(21, 0);
    this->bv_ += delta.block<3, 1>(24, 0);
    this->contact_ += delta.block<3, 1>(27, 0);
}

StateVec State::operator-(const State& other) {
    StateVec delta;
    Mat3D rot_delta = other.rot_.transpose() * this->rot_;
    delta.block<3, 1>(0, 0) = Log(rot_delta);
    delta.block<3, 1>(3, 0) = this->pos_ - other.pos_;
    delta.block<3, 1>(6, 0) = this->vel_ - other.vel_;
    delta.block<3, 1>(9, 0) = this->ba_ - other.ba_;
    delta.block<3, 1>(12, 0) = this->bw_ - other.bw_;
    delta.block<3, 1>(15, 0) = this->grav_ - other.grav_;
    delta.block<3, 1>(18, 0) = this->imu_a_ - other.imu_a_;
    delta.block<3, 1>(21, 0) = this->imu_w_ - other.imu_w_;
    delta.block<3, 1>(24, 0) = this->bv_ - other.bv_;
    delta.block<3, 1>(27, 0) = this->contact_ - other.contact_;
    return delta;
}

void ESKF::initProcessCovQ() {
    Q_.setZero();
    Q_.block<3, 3>(6, 6).diagonal() << config_.vel_process_cov, config_.vel_process_cov, config_.vel_process_cov;
    Q_.block<3, 3>(9, 9).diagonal() << config_.acc_bias_process_cov, config_.acc_bias_process_cov,
        config_.acc_bias_process_cov;
    Q_.block<3, 3>(12, 12).diagonal() << config_.gyr_bias_process_cov, config_.gyr_bias_process_cov,
        config_.gyr_bias_process_cov;
    Q_.block<3, 3>(18, 18).diagonal() << config_.imu_acc_process_cov, config_.imu_acc_process_cov,
        config_.imu_acc_process_cov;
    Q_.block<3, 3>(21, 21).diagonal() << config_.imu_gyr_process_cov, config_.imu_gyr_process_cov,
        config_.imu_gyr_process_cov;
    Q_.block<3, 3>(24, 24).diagonal() << config_.kin_bias_process_cov, config_.kin_bias_process_cov,
        config_.kin_bias_process_cov;
    Q_.block<3, 3>(27, 27).diagonal() << config_.contact_process_cov, config_.contact_process_cov,
        config_.contact_process_cov;
}

StateVec ESKF::getFunctionf(double dt) {
    StateVec vec = StateVec::Zero();
    vec.segment<3>(0) = dt * state_.imu_w_;
    vec.segment<3>(3) = dt * state_.vel_;
    vec.segment<3>(6) = dt * (state_.rot_ * state_.imu_a_ + state_.grav_);
    return vec;
}

StateF ESKF::getFx(double dt) {
    StateF Fx = StateF::Identity();
    // 旋转误差传播 Jacobian: ∂δθ_{k+1}/∂δθ_k = Exp(-ω*dt)
    // 推导（右乘误差定义 R_true = R_nom * Exp(δθ)）：
    //   R_{k+1,true} = R_k * Exp(δθ_k) * Exp(ω*dt)
    //                ≈ R_k * Exp(ω*dt) * Exp(Exp(-ω*dt)^T * δθ_k)  (BCH 近似)
    //   因此 δθ_{k+1} = Exp(-ω*dt) * δθ_k
    // 注意：applyLoopCorrection() 中的左乘修正 rot_ = delta_rot * rot_ 是全局修正，
    //       与此处的右乘局部扰动模型不冲突（修正的是名义状态，非误差状态）。
    Fx.block<3, 3>(0, 0) = Exp(Eigen::Matrix<double, 3, 1>(-dt * state_.imu_w_));
    // ∂δθ/∂δ(imu_w) = dt * I：旋转直接由 imu_w_（角速度估计量，索引21）驱动
    Fx.block<3, 3>(0, 21) = dt * Mat3D::Identity();
    // 【设计说明】Fx.block<3,3>(0, 12) 即 ∂δθ/∂δ(bw) 无需设置。
    // 与标准 ESKF（预测方程中使用 ω_meas - bw）不同，本系统将 imu_w_ 和 bw_ 分离为
    // 独立状态量。预测方程 rot += dt * imu_w_ 不含 bw_，bw_ 仅通过 IMU 观测更新
    // （观测模型 gyr_meas = imu_w_ + bw_）间接约束 imu_w_。
    // 同理，Fx.block<3,3>(6, 9) 即 ∂δv/∂δ(ba) 也无需设置，ba_ 不参与预测方程。
    Fx.block<3, 3>(3, 6) = dt * Mat3D::Identity();
    // 速度对旋转误差的 Jacobian: ∂δv/∂δθ = -dt * R * [a]×
    // 推导：v_{k+1} = v_k + dt*(R*a + g)，对 R_true = R*Exp(δθ) ≈ R*(I+[δθ]×) 求导
    //   δv_{k+1} = δv_k + dt * R * [δθ]× * a = δv_k - dt * R * [a]× * δθ
    // 注意：imu_a_ 是 ESKF 状态空间中的独立估计量（非 a_m - ba_），
    //       IMU 观测残差为 z_acc - imu_a_ - ba_，因此此处直接使用 imu_a_ 是正确的。
    Fx.block<3, 3>(6, 0) = (-dt) * state_.rot_ * SKEW_SYM_MATRIX(state_.imu_a_);
    // ∂δv/∂δg = dt * I（重力误差直接影响速度）
    Fx.block<3, 3>(6, 15) = dt * Mat3D::Identity();
    // ∂δv/∂δ(imu_a) = dt * R（加速度估计误差经旋转后影响速度）
    Fx.block<3, 3>(6, 18) = dt * state_.rot_;
    return Fx;
}

void ESKF::predict(double dt, bool prop_state, bool prop_cov) {
    if (prop_state) { state_ += getFunctionf(dt); }
    if (prop_cov) {
        StateF Fx = getFx(dt);
        cov_ = Fx * cov_ * Fx.transpose() + (dt * dt) * Q_;
        ensureCovStability();
    }
}

void ESKF::updateByPoints(ObsShared& obs_shared) {
    Eigen::Matrix<double, Eigen::Dynamic, 1>& z = obs_shared.pt_z;
    Eigen::Matrix<double, Eigen::Dynamic, 6>& h = obs_shared.pt_h;
    Eigen::Matrix<double, Eigen::Dynamic, 1>& r = obs_shared.pt_R;

    int dof_measurements = static_cast<int>(h.rows());

    if (dof_measurements == 1) {
        Eigen::Matrix<double, DIM_STATE, 1> PHT = cov_.block<DIM_STATE, 6>(0, 0) * h.transpose();
        double HPHT_R_inv = 1 / (0.0001 + (h * PHT.topRows(6))(0) + r(0));
        Eigen::Matrix<double, DIM_STATE, 1> K = HPHT_R_inv * PHT;
        StateVec delta_x = K * z;
        state_ += delta_x;
        cov_ = cov_ - K * h * cov_.block<6, DIM_STATE>(0, 0);
        ensureCovStability();
    } else {
        Eigen::MatrixXd PHT = cov_.block<DIM_STATE, 6>(0, 0) * h.transpose();
        Eigen::MatrixXd HPHT_R = h * PHT.topRows(6);
        HPHT_R.diagonal() += r;
        Eigen::MatrixXd K = PHT * HPHT_R.inverse();
        StateVec delta_x = K * z;
        state_ += delta_x;
        cov_ = cov_ - K * h * cov_.block<6, DIM_STATE>(0, 0);
        ensureCovStability();
    }

    enforceGravityConstraint();
}

void ESKF::updateByImu(ObsShared& obs_shared) {
    // simplify by matlab
    Eigen::Matrix<double, DIM_STATE, 6> PHT = cov_.block<DIM_STATE, 6>(0, 9) + cov_.block<DIM_STATE, 6>(0, 18);
    Eigen::Matrix<double, 6, DIM_STATE> HP = cov_.block<6, DIM_STATE>(9, 0) + cov_.block<6, DIM_STATE>(18, 0);
    Eigen::Matrix<double, 6, 6> HPHT = PHT.block<6, 6>(9, 0) + PHT.block<6, 6>(18, 0);
    HPHT.diagonal() += obs_shared.ki_R;
    Eigen::Matrix<double, DIM_STATE, 6> K = PHT * HPHT.inverse();
    StateVec delta_x = K * obs_shared.ki_z;
    state_ += delta_x;
    cov_ -= K * HP;
    ensureCovStability();
    enforceGravityConstraint();
}

void ESKF::updateByKinImu(ObsShared& obs_shared) {
    Eigen::MatrixXd PHT = cov_ * obs_shared.ki_h.transpose();
    Eigen::MatrixXd HPHT = obs_shared.ki_h * PHT;
    HPHT.diagonal() += obs_shared.ki_R;
    Eigen::MatrixXd K = PHT * HPHT.inverse();
    StateVec delta_x = K * obs_shared.ki_z;
    state_ += delta_x;
    cov_ = cov_ - K * obs_shared.ki_h * cov_;
    ensureCovStability();
    enforceGravityConstraint();
}

void ESKF::ensureCovStability() {
    // 1. NaN/Inf 检测：若协方差矩阵包含 NaN 或 Inf，重置为安全值
    if (!cov_.allFinite()) {
        LOG(ERROR) << "[ESKF] 协方差矩阵包含 NaN/Inf，重置为对角矩阵";
        cov_.setIdentity();
        cov_ *= 0.001;
        return;
    }

    // 2. 对称化：消除浮点累积导致的非对称误差
    cov_ = (cov_ + cov_.transpose()) * 0.5;

    // 3. 对角元素钳位：负值钳位到 1e-10，超大值钳位到 1e6
    constexpr double kMinDiag = 1e-10;
    constexpr double kMaxDiag = 1e6;
    for (int i = 0; i < DIM_STATE; ++i) {
        if (cov_(i, i) < kMinDiag) {
            cov_(i, i) = kMinDiag;
        } else if (cov_(i, i) > kMaxDiag) {
            cov_(i, i) = kMaxDiag;
        }
    }
}

void ESKF::enforceGravityConstraint() {
    constexpr double kGravityNominal = 9.81;
    constexpr double kGravityTolerance = 0.05;  // 5% 容差
    double g_norm = state_.grav_.norm();
    if (g_norm < kGravityNominal * (1.0 - kGravityTolerance) ||
        g_norm > kGravityNominal * (1.0 + kGravityTolerance)) {
        Vec3D grav_before = state_.grav_;
        state_.grav_ = state_.grav_.normalized() * kGravityNominal;
        LOG(WARNING) << "[ESKF] 重力向量模长偏离标称值，已修正: "
                     << "修正前=[" << grav_before.transpose() << "] 模长=" << g_norm
                     << " -> 修正后=[" << state_.grav_.transpose() << "] 模长=" << kGravityNominal;
    }
}

}  // namespace legkilo