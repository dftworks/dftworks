use dfttypes::*;
use ndarray::Array3;
use types::c64;
use types::{Matrix, MatrixExt, MatrixF64Ext};

use crate::ldapz::pz_correlation_spin;
use crate::XC;

// -----------------------------------------------------------------------------
// PBE (GGA) XC implementation notes
// -----------------------------------------------------------------------------
//
// We evaluate, point-by-point on the FFT real-space mesh:
//   f(rho, |grad rho|) = rho * eps_xc(rho, |grad rho|)
//
// and return:
//   exc(r)  = eps_xc(r)
//   vxc(r)  = d f / d rho - div( (d f / d|grad rho|) * grad rho / |grad rho| )
//
// The second term is the key GGA correction that is required for
// variational consistency (and therefore consistent HF/Pulay force behavior).
// -----------------------------------------------------------------------------
pub struct XCPBE {}

impl XCPBE {
    pub fn new() -> XCPBE {
        XCPBE {}
    }
}

impl XC for XCPBE {
    fn potential_and_energy(
        &self,
        gvec: &gvector::GVector,
        pwden: &pwdensity::PWDensity,
        rgtrans: &rgtransform::RGTransform,
        rho: &RHOR,
        vxc: &mut VXCR,
        exc: &mut Array3<c64>,
    ) {
        match (rho, vxc) {
            // Non-spin workflow: one density channel and one XC potential field.
            (RHOR::NonSpin(rho), VXCR::NonSpin(vxc)) => {
                compute_nonspin_potential(gvec, pwden, rgtrans, rho, vxc, exc);
            }
            // Spin-collinear workflow: build channel-wise potentials and combine
            // channel energy densities into a total per-point eps_xc.
            (RHOR::Spin(rho_up, rho_dn), VXCR::Spin(vxc_up, vxc_dn)) => {
                compute_spin_potential(gvec, pwden, rgtrans, rho_up, rho_dn, vxc_up, vxc_dn, exc);
            }
            _ => panic!("PBE XC called with inconsistent rho/vxc spin variants"),
        }
    }

    fn stress_correction_nonspin(
        &self,
        gvec: &gvector::GVector,
        pwden: &pwdensity::PWDensity,
        rgtrans: &rgtransform::RGTransform,
        rho: &Array3<c64>,
    ) -> Matrix<f64> {
        stress_correction_nonspin(gvec, pwden, rgtrans, rho)
    }

    fn stress_correction_spin(
        &self,
        gvec: &gvector::GVector,
        pwden: &pwdensity::PWDensity,
        rgtrans: &rgtransform::RGTransform,
        rho_up: &Array3<c64>,
        rho_dn: &Array3<c64>,
    ) -> Matrix<f64> {
        stress_correction_spin(gvec, pwden, rgtrans, rho_up, rho_dn)
    }
}

fn compute_nonspin_potential(
    gvec: &gvector::GVector,
    pwden: &pwdensity::PWDensity,
    rgtrans: &rgtransform::RGTransform,
    rho: &Array3<c64>,
    vxc: &mut Array3<c64>,
    exc: &mut Array3<c64>,
) {
    let nfft = rho.as_slice().len();

    // 1) Build Cartesian components of grad rho on the real-space mesh.
    let mut grad_x = Array3::<c64>::new(rho.shape());
    let mut grad_y = Array3::<c64>::new(rho.shape());
    let mut grad_z = Array3::<c64>::new(rho.shape());
    rgtrans.gradient_r3d(
        gvec,
        pwden,
        rho.as_slice(),
        grad_x.as_mut_slice(),
        grad_y.as_mut_slice(),
        grad_z.as_mut_slice(),
    );

    // 2) Build:
    //    - local_part[i] = d f / d rho
    //    - exc[i]        = eps_xc
    //    - B[i]          = (d f / d|grad rho|) * grad rho / |grad rho|
    //      where f = rho * eps_xc.
    let mut local_part = vec![0.0; nfft];
    let mut bx = vec![c64::new(0.0, 0.0); nfft];
    let mut by = vec![c64::new(0.0, 0.0); nfft];
    let mut bz = vec![c64::new(0.0, 0.0); nfft];

    build_channel_terms(
        rho.as_slice(),
        grad_x.as_slice(),
        grad_y.as_slice(),
        grad_z.as_slice(),
        &mut local_part,
        exc.as_mut_slice(),
        &mut bx,
        &mut by,
        &mut bz,
    );

    // 3) Compute divergence of B using FFT derivatives.
    let mut div_b = vec![c64::new(0.0, 0.0); nfft];
    rgtrans.divergence_r3d(gvec, pwden, &bx, &by, &bz, &mut div_b);

    // 4) Final GGA potential: v_xc = d f / d rho - div(B).
    // Imaginary parts are numerical noise only; keep potential real.
    let vxc_slice = vxc.as_mut_slice();
    for i in 0..nfft {
        vxc_slice[i] = c64::new(local_part[i] - div_b[i].re, 0.0);
    }
}

// -----------------------------------------------------------------------------
// Spin-polarized PBE
// -----------------------------------------------------------------------------
//
// Energy per volume f = f_x + f_c, with g_s = |grad rho_s| and g = |grad rho|:
//
//   f_x = rho_up * eps_x(2 rho_up, 2 g_up) + rho_dn * eps_x(2 rho_dn, 2 g_dn)
//         (exact spin scaling of exchange: E_x[up, dn] = (E_x[2 up] + E_x[2 dn]) / 2)
//   f_c = rho * [ eps_c^LDA(rho, zeta) + H(eps_c^LDA, phi, t) ]
//         phi = ((1 + zeta)^(2/3) + (1 - zeta)^(2/3)) / 2,  t = g / (2 phi k_s rho)
//
// For rho_up = rho_dn this is exactly the spin-unpolarized PBE above.
//
// Potential for spin s:
//   v_s = d f / d rho_s - div(B_s)
//   B_s = (d f_x / d g_s) grad rho_s / g_s + (d f_c / d g) grad rho / g
// -----------------------------------------------------------------------------

fn compute_spin_potential(
    gvec: &gvector::GVector,
    pwden: &pwdensity::PWDensity,
    rgtrans: &rgtransform::RGTransform,
    rho_up: &Array3<c64>,
    rho_dn: &Array3<c64>,
    vxc_up: &mut Array3<c64>,
    vxc_dn: &mut Array3<c64>,
    exc: &mut Array3<c64>,
) {
    let nfft = rho_up.as_slice().len();
    let grad_up = gradient(gvec, pwden, rgtrans, rho_up);
    let grad_dn = gradient(gvec, pwden, rgtrans, rho_dn);

    let terms = build_spin_terms(rho_up.as_slice(), rho_dn.as_slice(), &grad_up, &grad_dn);

    let mut div_up = vec![c64::new(0.0, 0.0); nfft];
    let mut div_dn = vec![c64::new(0.0, 0.0); nfft];
    let [bux, buy, buz] = &terms.b_up;
    let [bdx, bdy, bdz] = &terms.b_dn;
    rgtrans.divergence_r3d(gvec, pwden, bux, buy, buz, &mut div_up);
    rgtrans.divergence_r3d(gvec, pwden, bdx, bdy, bdz, &mut div_dn);

    let vxc_up_slice = vxc_up.as_mut_slice();
    let vxc_dn_slice = vxc_dn.as_mut_slice();
    let exc_slice = exc.as_mut_slice();
    for i in 0..nfft {
        vxc_up_slice[i] = c64::new(terms.local_up[i] - div_up[i].re, 0.0);
        vxc_dn_slice[i] = c64::new(terms.local_dn[i] - div_dn[i].re, 0.0);
        exc_slice[i] = c64::new(terms.eps[i], 0.0);
    }
}

/// Cartesian components of grad rho on the real-space mesh.
fn gradient(
    gvec: &gvector::GVector,
    pwden: &pwdensity::PWDensity,
    rgtrans: &rgtransform::RGTransform,
    rho: &Array3<c64>,
) -> [Vec<c64>; 3] {
    let n = rho.as_slice().len();
    let mut gx = vec![c64::new(0.0, 0.0); n];
    let mut gy = vec![c64::new(0.0, 0.0); n];
    let mut gz = vec![c64::new(0.0, 0.0); n];
    rgtrans.gradient_r3d(gvec, pwden, rho.as_slice(), &mut gx, &mut gy, &mut gz);
    [gx, gy, gz]
}

/// Per-point pieces of the spin-polarized PBE potential (see the note above).
struct SpinTerms {
    /// d f / d rho_up and d f / d rho_dn
    local_up: Vec<f64>,
    local_dn: Vec<f64>,
    /// eps_xc = f / rho
    eps: Vec<f64>,
    /// B_up and B_dn, x/y/z components
    b_up: [Vec<c64>; 3],
    b_dn: [Vec<c64>; 3],
}

fn build_spin_terms(
    rho_up: &[c64],
    rho_dn: &[c64],
    grad_up: &[Vec<c64>; 3],
    grad_dn: &[Vec<c64>; 3],
) -> SpinTerms {
    let n = rho_up.len();
    let zero = || vec![c64::new(0.0, 0.0); n];
    let mut terms = SpinTerms {
        local_up: vec![0.0; n],
        local_dn: vec![0.0; n],
        eps: vec![0.0; n],
        b_up: [zero(), zero(), zero()],
        b_dn: [zero(), zero(), zero()],
    };

    for i in 0..n {
        let ru = rho_up[i].norm().max(RHO_FLOOR);
        let rd = rho_dn[i].norm().max(RHO_FLOOR);

        let gu = [grad_up[0][i].re, grad_up[1][i].re, grad_up[2][i].re];
        let gd = [grad_dn[0][i].re, grad_dn[1][i].re, grad_dn[2][i].re];
        let g = [gu[0] + gd[0], gu[1] + gd[1], gu[2] + gd[2]];
        let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let (gu_norm, gd_norm, g_norm) = (norm(gu), norm(gd), norm(g));

        // exchange: each spin on its own
        let fx_up = exchange_energy_density_spin(ru, gu_norm);
        let fx_dn = exchange_energy_density_spin(rd, gd_norm);
        let dfx_drho_up =
            central_difference(|r| exchange_energy_density_spin(r, gu_norm), ru, RHO_FLOOR);
        let dfx_drho_dn =
            central_difference(|r| exchange_energy_density_spin(r, gd_norm), rd, RHO_FLOOR);
        let dfx_dg_up = central_difference(|x| exchange_energy_density_spin(ru, x), gu_norm, 0.0);
        let dfx_dg_dn = central_difference(|x| exchange_energy_density_spin(rd, x), gd_norm, 0.0);

        // correlation: total density, spin polarization and total gradient
        let fc = correlation_energy_density_spin(ru, rd, g_norm);
        let dfc_drho_up = central_difference(
            |r| correlation_energy_density_spin(r, rd, g_norm),
            ru,
            RHO_FLOOR,
        );
        let dfc_drho_dn = central_difference(
            |r| correlation_energy_density_spin(ru, r, g_norm),
            rd,
            RHO_FLOOR,
        );
        let dfc_dg =
            central_difference(|x| correlation_energy_density_spin(ru, rd, x), g_norm, 0.0);

        terms.local_up[i] = dfx_drho_up + dfc_drho_up;
        terms.local_dn[i] = dfx_drho_dn + dfc_drho_dn;
        terms.eps[i] = (fx_up + fx_dn + fc) / (ru + rd);

        // B_s = (d f_x / d g_s) grad rho_s / g_s + (d f_c / d g) grad rho / g,
        // with the same guard against tiny gradients as the spin-unpolarized code.
        let unit = |v: [f64; 3], v_norm: f64, coeff: f64| -> [f64; 3] {
            if v_norm > GRAD_FLOOR {
                let c = coeff / v_norm;
                [c * v[0], c * v[1], c * v[2]]
            } else {
                [0.0; 3]
            }
        };
        let bx_up = unit(gu, gu_norm, dfx_dg_up);
        let bx_dn = unit(gd, gd_norm, dfx_dg_dn);
        let bc = unit(g, g_norm, dfc_dg);
        for k in 0..3 {
            terms.b_up[k][i] = c64::new(bx_up[k] + bc[k], 0.0);
            terms.b_dn[k][i] = c64::new(bx_dn[k] + bc[k], 0.0);
        }
    }

    terms
}

/// Exchange energy per volume of one spin: rho_s * eps_x(2 rho_s, 2 g_s).
#[inline]
fn exchange_energy_density_spin(rho_s: f64, grad_norm_s: f64) -> f64 {
    let rho_s = rho_s.max(RHO_FLOOR);
    rho_s * eps_x_pbe_nonspin(2.0 * rho_s, 2.0 * grad_norm_s.max(0.0))
}

/// Correlation energy per volume: rho * (eps_c^LDA(rho, zeta) + H).
#[inline]
fn correlation_energy_density_spin(rho_up: f64, rho_dn: f64, grad_norm: f64) -> f64 {
    let rho = rho_up.max(RHO_FLOOR) + rho_dn.max(RHO_FLOOR);
    let zeta = ((rho_up - rho_dn) / rho).clamp(-1.0, 1.0);
    let (_, _, eps_c_lda) = pz_correlation_spin(rho, zeta);

    // phi(zeta) has an infinite derivative at |zeta| = 1, which would make the
    // minority-spin potential diverge where that spin's density vanishes (and keep
    // a fully polarized start from ever depolarizing). As in libxc and Quantum
    // ESPRESSO, keep |zeta| slightly below 1 here.
    let zeta_phi = zeta.clamp(-1.0 + ZETA_GAP, 1.0 - ZETA_GAP);
    let phi = 0.5 * ((1.0 + zeta_phi).powf(TWO_THIRD) + (1.0 - zeta_phi).powf(TWO_THIRD));
    let phi3 = phi * phi * phi;

    let kf = (3.0 * PI * PI * rho).powf(ONE_THIRD);
    let ks = (FOURPI * kf / PI).sqrt();
    let t = grad_norm.max(0.0) / (2.0 * phi * ks * rho).max(RHO_FLOOR);
    let t2 = t * t;

    let exp_arg = (-eps_c_lda / (GAMMA * phi3)).clamp(-50.0, 50.0);
    let a = (BETA / GAMMA) / (exp_arg.exp() - 1.0).max(1.0E-14);
    let at2 = a * t2;
    let h = GAMMA * phi3 * (1.0 + (BETA / GAMMA) * t2 * (1.0 + at2) / (1.0 + at2 + at2 * at2)).ln();

    rho * (eps_c_lda + h)
}

/// Central finite difference df/dx, with the step rule of pbe_local_derivatives.
#[inline]
fn central_difference(f: impl Fn(f64) -> f64, x: f64, floor: f64) -> f64 {
    let h = (x * 1.0E-6).max(1.0E-10);
    let x_p = x + h;
    let x_m = (x - h).max(floor);
    (f(x_p) - f(x_m)) / (x_p - x_m)
}

pub(crate) fn stress_correction_nonspin(
    gvec: &gvector::GVector,
    pwden: &pwdensity::PWDensity,
    rgtrans: &rgtransform::RGTransform,
    rho: &Array3<c64>,
) -> Matrix<f64> {
    let nfft = rho.as_slice().len();
    let mut grad_x = Array3::<c64>::new(rho.shape());
    let mut grad_y = Array3::<c64>::new(rho.shape());
    let mut grad_z = Array3::<c64>::new(rho.shape());
    rgtrans.gradient_r3d(
        gvec,
        pwden,
        rho.as_slice(),
        grad_x.as_mut_slice(),
        grad_y.as_mut_slice(),
        grad_z.as_mut_slice(),
    );

    let mut local_part = vec![0.0; nfft];
    let mut eps = vec![c64::new(0.0, 0.0); nfft];
    let mut bx = vec![c64::new(0.0, 0.0); nfft];
    let mut by = vec![c64::new(0.0, 0.0); nfft];
    let mut bz = vec![c64::new(0.0, 0.0); nfft];

    build_channel_terms(
        rho.as_slice(),
        grad_x.as_slice(),
        grad_y.as_slice(),
        grad_z.as_slice(),
        &mut local_part,
        &mut eps,
        &mut bx,
        &mut by,
        &mut bz,
    );

    let mut stress = Matrix::<f64>::new(3, 3);
    let weight = 1.0 / nfft as f64;

    for i in 0..nfft {
        let b = [bx[i].re, by[i].re, bz[i].re];
        let grad = [
            grad_x.as_slice()[i].re,
            grad_y.as_slice()[i].re,
            grad_z.as_slice()[i].re,
        ];

        for alpha in 0..3 {
            for beta in 0..3 {
                stress[(alpha, beta)] += weight * b[alpha] * grad[beta];
            }
        }
    }

    stress.symmetrize();
    stress
}

pub(crate) fn stress_correction_spin(
    gvec: &gvector::GVector,
    pwden: &pwdensity::PWDensity,
    rgtrans: &rgtransform::RGTransform,
    rho_up: &Array3<c64>,
    rho_dn: &Array3<c64>,
) -> Matrix<f64> {
    let nfft = rho_up.as_slice().len();
    let grad_up = gradient(gvec, pwden, rgtrans, rho_up);
    let grad_dn = gradient(gvec, pwden, rgtrans, rho_dn);
    let terms = build_spin_terms(rho_up.as_slice(), rho_dn.as_slice(), &grad_up, &grad_dn);

    // sum over spins of B_s (x) grad rho_s
    let mut stress = Matrix::<f64>::new(3, 3);
    let weight = 1.0 / nfft as f64;
    for i in 0..nfft {
        for alpha in 0..3 {
            for beta in 0..3 {
                stress[(alpha, beta)] += weight
                    * (terms.b_up[alpha][i].re * grad_up[beta][i].re
                        + terms.b_dn[alpha][i].re * grad_dn[beta][i].re);
            }
        }
    }

    stress.symmetrize();
    stress
}

fn build_channel_terms(
    rho: &[c64],
    grad_x: &[c64],
    grad_y: &[c64],
    grad_z: &[c64],
    local_part: &mut [f64],
    eps_out: &mut [c64],
    bx: &mut [c64],
    by: &mut [c64],
    bz: &mut [c64],
) {
    // Per-grid-point helper shared by spin/non-spin code:
    // - compute local derivative d f / d rho
    // - compute eps_xc
    // - build the B vector used in the divergence correction
    //   B = (d f / d|grad rho|) * grad rho / |grad rho|.
    for i in 0..rho.len() {
        let r = rho[i].norm().max(RHO_FLOOR);

        let gx = grad_x[i].re;
        let gy = grad_y[i].re;
        let gz = grad_z[i].re;
        let grad_norm = (gx * gx + gy * gy + gz * gz).sqrt();

        let (df_drho, df_dgrad, eps) = pbe_local_derivatives(r, grad_norm);
        local_part[i] = df_drho;
        eps_out[i] = c64::new(eps, 0.0);

        // Guard against tiny |grad rho| to avoid numerical blow-up in
        // grad rho / |grad rho| and keep B continuous around zero gradient.
        if grad_norm > GRAD_FLOOR {
            let coeff = df_dgrad / grad_norm;
            bx[i] = c64::new(coeff * gx, 0.0);
            by[i] = c64::new(coeff * gy, 0.0);
            bz[i] = c64::new(coeff * gz, 0.0);
        } else {
            bx[i] = c64::new(0.0, 0.0);
            by[i] = c64::new(0.0, 0.0);
            bz[i] = c64::new(0.0, 0.0);
        }
    }
}

#[inline]
fn pbe_local_derivatives(rho: f64, grad_norm: f64) -> (f64, f64, f64) {
    // Local derivatives of f(rho, g) = rho * eps_xc(rho, g) with
    // g = |grad rho|. We use central finite differences because this keeps
    // the implementation compact while staying consistent with the same
    // energy-density formulas used in production.
    let rho0 = rho.max(RHO_FLOOR);
    let g0 = grad_norm.max(0.0);

    let eps = eps_xc_pbe_nonspin(rho0, g0);

    let drho = (rho0 * 1.0E-6).max(1.0E-10);
    let rho_p = rho0 + drho;
    let rho_m = (rho0 - drho).max(RHO_FLOOR);

    let f_p = pbe_energy_density(rho_p, g0);
    let f_m = pbe_energy_density(rho_m, g0);
    let df_drho = (f_p - f_m) / (rho_p - rho_m);

    // Derivative w.r.t. gradient magnitude at fixed rho.
    let dgrad = (g0 * 1.0E-6).max(1.0E-10);
    let g_p = g0 + dgrad;
    let g_m = (g0 - dgrad).max(0.0);

    let df_dgrad = if g_p > g_m {
        let fg_p = pbe_energy_density(rho0, g_p);
        let fg_m = pbe_energy_density(rho0, g_m);
        (fg_p - fg_m) / (g_p - g_m)
    } else {
        0.0
    };

    (df_drho, df_dgrad, eps)
}

#[inline]
fn pbe_energy_density(rho: f64, grad_norm: f64) -> f64 {
    // f = rho * eps_xc; this is the quantity whose functional derivative
    // generates the XC potential in GGA.
    let rho = rho.max(RHO_FLOOR);
    rho * eps_xc_pbe_nonspin(rho, grad_norm.max(0.0))
}

const PI: f64 = std::f64::consts::PI;
const FOURPI: f64 = 4.0 * PI;
const ONE_THIRD: f64 = 1.0 / 3.0;
const TWO_THIRD: f64 = 2.0 / 3.0;

const RHO_FLOOR: f64 = 1.0E-20;
const GRAD_FLOOR: f64 = 1.0E-16;
/// Smallest 1 - |zeta| used in phi(zeta) of spin-polarized PBE correlation.
const ZETA_GAP: f64 = 1.0E-6;

// PBE constants
const KAPPA: f64 = 0.804;
const MU: f64 = 0.219_514_972_764_517_1;
const BETA: f64 = 0.066_724_550_603_149_22;
const GAMMA: f64 = 0.031_090_690_869_654_9; // (1 - ln 2) / pi^2

#[inline]
fn eps_xc_pbe_nonspin(rho: f64, grad_norm: f64) -> f64 {
    // Total PBE energy density per particle:
    // eps_xc = eps_x + eps_c
    let ex = eps_x_pbe_nonspin(rho, grad_norm);
    let ec = eps_c_pbe_nonspin(rho, grad_norm);
    ex + ec
}

#[inline]
fn eps_x_pbe_nonspin(rho: f64, grad_norm: f64) -> f64 {
    // LDA exchange: eps_x = Cx * rho^(1/3)
    let cx = -0.75 * (3.0 / PI).powf(ONE_THIRD);
    let eps_x_lda = cx * rho.powf(ONE_THIRD);

    // Reduced gradient s = |grad rho| / (2 k_F rho), k_F = (3 pi^2 rho)^(1/3)
    let kf = (3.0 * PI * PI * rho).powf(ONE_THIRD);
    let s = grad_norm / (2.0 * kf * rho).max(RHO_FLOOR);
    let s2 = s * s;

    let fx = 1.0 + KAPPA - KAPPA / (1.0 + MU * s2 / KAPPA);
    eps_x_lda * fx
}

#[inline]
fn eps_c_pbe_nonspin(rho: f64, grad_norm: f64) -> f64 {
    // Correlation uses PBE correction around an LDA (PZ) base:
    // eps_c = eps_c^LDA + H(rs, t).
    let (_vc_lda, eps_c_lda) = evc_pz_unpolarized(rho);

    // PBE correlation gradient correction H(rs, t)
    let kf = (3.0 * PI * PI * rho).powf(ONE_THIRD);
    let ks = (FOURPI * kf / PI).sqrt();
    let t = grad_norm / (2.0 * ks * rho).max(RHO_FLOOR);
    let t2 = t * t;

    let exp_arg = (-eps_c_lda / GAMMA).clamp(-50.0, 50.0);
    let a = (BETA / GAMMA) / (exp_arg.exp() - 1.0).max(1.0E-14);
    let at2 = a * t2;
    let h = GAMMA * (1.0 + (BETA / GAMMA) * t2 * (1.0 + at2) / (1.0 + at2 + at2 * at2)).ln();

    eps_c_lda + h
}

#[inline]
fn evc_pz_unpolarized(rho: f64) -> (f64, f64) {
    // Perdew-Zunger LDA correlation parameterization (unpolarized).
    // Returns (v_c^LDA, eps_c^LDA).
    let rs = (3.0 / FOURPI / rho).powf(ONE_THIRD);

    if rs > 1.0 {
        const GAMMA_U: f64 = -0.1423;
        const BETA1_U: f64 = 1.0529;
        const BETA2_U: f64 = 0.3334;

        let rroot = rs.sqrt();
        let dt = 1.0 + BETA1_U * rroot + BETA2_U * rs;
        let ec = GAMMA_U / dt;
        let nt = 1.0 + 7.0 / 6.0 * BETA1_U * rroot + 4.0 / 3.0 * BETA2_U * rs;
        let vc = ec * nt / dt;
        (vc, ec)
    } else {
        const A_U: f64 = 0.0311;
        const B_U: f64 = -0.048;
        const C_U: f64 = 0.0020;
        const D_U: f64 = -0.0116;

        let rln = rs.ln();
        let vc = A_U * rln
            + (B_U - A_U * ONE_THIRD)
            + TWO_THIRD * C_U * rs * rln
            + ONE_THIRD * (2.0 * D_U - C_U) * rs;
        let ec = A_U * rln + B_U + C_U * rs * rln + D_U * rs;
        (vc, ec)
    }
}

#[cfg(test)]
fn make_xc_test_context(
    shape: [usize; 3],
    ecut: f64,
) -> (
    gvector::GVector,
    pwdensity::PWDensity,
    rgtransform::RGTransform,
) {
    // Lightweight cubic context for unit tests that need FFT gradients.
    let latt = lattice::Lattice::new(&[8.0, 0.0, 0.0], &[0.0, 8.0, 0.0], &[0.0, 0.0, 8.0]);
    let gvec = gvector::GVector::new(&latt, shape[0], shape[1], shape[2]);
    let pwden = pwdensity::PWDensity::new(ecut, &gvec);
    let rgtrans = rgtransform::RGTransform::new(shape[0], shape[1], shape[2]);
    (gvec, pwden, rgtrans)
}

#[cfg(test)]
fn eval_nonspin_vxc_exc(
    rho_data: Vec<c64>,
    shape: [usize; 3],
    gvec: &gvector::GVector,
    pwden: &pwdensity::PWDensity,
    rgtrans: &rgtransform::RGTransform,
) -> (Array3<c64>, Array3<c64>) {
    // Convenience helper so tests can evaluate XC for arbitrary rho snapshots.
    let rho = RHOR::NonSpin(Array3::from_vec(shape, rho_data));
    let mut vxc = VXCR::NonSpin(Array3::new(shape));
    let mut exc = Array3::<c64>::new(shape);
    XCPBE::new().potential_and_energy(gvec, pwden, rgtrans, &rho, &mut vxc, &mut exc);
    (vxc.as_non_spin().unwrap().clone(), exc)
}

#[test]
fn test_pbe_nonspin_finite_outputs() {
    // Smoke test: basic finiteness in a smoothly varying density field.
    let shape = [4, 4, 4];
    let n = shape[0] * shape[1] * shape[2];

    let mut rho_data = Vec::with_capacity(n);
    for i in 0..n {
        let x = i as f64 / n as f64;
        rho_data.push(c64::new(0.02 + 0.005 * (2.0 * PI * x).sin(), 0.0));
    }

    let rho = RHOR::NonSpin(Array3::from_vec(shape, rho_data));
    let mut vxc = VXCR::NonSpin(Array3::new(shape));
    let mut exc = Array3::<c64>::new(shape);

    let (gvec, pwden, rgtrans) = make_xc_test_context(shape, 30.0);
    XCPBE::new().potential_and_energy(&gvec, &pwden, &rgtrans, &rho, &mut vxc, &mut exc);

    for (v, e) in vxc
        .as_non_spin()
        .unwrap()
        .as_slice()
        .iter()
        .zip(exc.as_slice().iter())
    {
        assert!(v.re.is_finite());
        assert!(e.re.is_finite());
    }
}

#[test]
fn test_pbe_nonspin_variational_consistency() {
    // Core regression for force consistency:
    // check that \int v_xc * delta_rho matches finite-difference derivative
    // of \int rho * eps_xc under rho -> rho +/- alpha * delta_rho.
    let shape = [6, 6, 6];
    let n = shape[0] * shape[1] * shape[2];
    let alpha = 1.0E-4;

    let mut rho0 = Vec::with_capacity(n);
    let mut drho = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f64 / n as f64;
        let p = 2.0 * PI * t;

        // Keep rho well above the floor so the derivative is smooth.
        let rho = 0.03 + 0.004 * p.sin() + 0.002 * (2.0 * p).cos();
        let delta = 0.01 * (p.cos() + 0.5 * (3.0 * p).sin());

        rho0.push(c64::new(rho, 0.0));
        drho.push(c64::new(delta, 0.0));
    }

    let (gvec, pwden, rgtrans) = make_xc_test_context(shape, 30.0);

    let (vxc0, exc0) = eval_nonspin_vxc_exc(rho0.clone(), shape, &gvec, &pwden, &rgtrans);

    let mut rho_p = Vec::with_capacity(n);
    let mut rho_m = Vec::with_capacity(n);
    for i in 0..n {
        rho_p.push(c64::new(
            (rho0[i].re + alpha * drho[i].re).max(RHO_FLOOR),
            0.0,
        ));
        rho_m.push(c64::new(
            (rho0[i].re - alpha * drho[i].re).max(RHO_FLOOR),
            0.0,
        ));
    }

    let (_vxc_p, exc_p) = eval_nonspin_vxc_exc(rho_p.clone(), shape, &gvec, &pwden, &rgtrans);
    let (_vxc_m, exc_m) = eval_nonspin_vxc_exc(rho_m.clone(), shape, &gvec, &pwden, &rgtrans);

    let mut e0 = 0.0;
    let mut ep = 0.0;
    let mut em = 0.0;
    let mut linear = 0.0;

    for i in 0..n {
        e0 += rho0[i].re * exc0.as_slice()[i].re;
        ep += rho_p[i].re * exc_p.as_slice()[i].re;
        em += rho_m[i].re * exc_m.as_slice()[i].re;
        linear += vxc0.as_slice()[i].re * drho[i].re;
    }

    let n_inv = 1.0 / n as f64;
    e0 *= n_inv;
    ep *= n_inv;
    em *= n_inv;
    linear *= n_inv;

    let fd = (ep - em) / (2.0 * alpha);
    let abs_err = (fd - linear).abs();
    let rel_err = abs_err / fd.abs().max(1.0E-12);

    // Use a conservative tolerance because both v_xc and FD are computed numerically.
    assert!(
        rel_err < 5.0E-3,
        "PBE variational consistency failed: fd={:.6e}, linear={:.6e}, abs={:.3e}, rel={:.3e}, e0={:.6e}",
        fd,
        linear,
        abs_err,
        rel_err,
        e0
    );
}

#[test]
fn test_pbe_gradient_changes_energy_density() {
    // Ensure gradient channel is active (not silently ignored).
    let rho = 0.03;
    let e0 = eps_xc_pbe_nonspin(rho, 0.0);
    let e1 = eps_xc_pbe_nonspin(rho, 1.0E-3);
    assert!((e0 - e1).abs() > 1.0E-12);
}

#[test]
fn test_pbe_stress_correction_zero_for_uniform_density() {
    let shape = [4, 4, 4];
    let rho = Array3::from_vec(
        shape,
        vec![c64::new(0.03, 0.0); shape[0] * shape[1] * shape[2]],
    );
    let (gvec, pwden, rgtrans) = make_xc_test_context(shape, 30.0);

    let stress = stress_correction_nonspin(&gvec, &pwden, &rgtrans, &rho);

    for value in stress.as_slice() {
        assert!(value.abs() < 1.0E-12);
    }
}

#[test]
fn test_pbe_spin_finite_outputs() {
    // Smoke test for spin branch.
    let shape = [4, 4, 4];
    let n = shape[0] * shape[1] * shape[2];

    let mut rho_up_data = Vec::with_capacity(n);
    let mut rho_dn_data = Vec::with_capacity(n);
    for i in 0..n {
        let x = i as f64 / n as f64;
        rho_up_data.push(c64::new(0.018 + 0.004 * (2.0 * PI * x).sin(), 0.0));
        rho_dn_data.push(c64::new(0.012 + 0.003 * (2.0 * PI * x).cos(), 0.0));
    }

    let rho = RHOR::Spin(
        Array3::from_vec(shape, rho_up_data),
        Array3::from_vec(shape, rho_dn_data),
    );

    let mut vxc = VXCR::Spin(Array3::new(shape), Array3::new(shape));
    let mut exc = Array3::<c64>::new(shape);

    let (gvec, pwden, rgtrans) = make_xc_test_context(shape, 30.0);
    XCPBE::new().potential_and_energy(&gvec, &pwden, &rgtrans, &rho, &mut vxc, &mut exc);

    let (vup, vdn) = vxc.as_spin().unwrap();
    for ((vu, vd), e) in vup
        .as_slice()
        .iter()
        .zip(vdn.as_slice().iter())
        .zip(exc.as_slice().iter())
    {
        assert!(vu.re.is_finite());
        assert!(vd.re.is_finite());
        assert!(e.re.is_finite());
    }
}
