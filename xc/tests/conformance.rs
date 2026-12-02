// Conformance tests: every exchange-correlation functional, built through `xc::new`,
// must pass the same checks, for spin-unpolarized and spin-polarized densities.
// Atomic units: densities in bohr^-3, energies in Hartree.

use control::XcScheme;
use dfttypes::{RHOR, VXCR};
use gvector::GVector;
use ndarray::Array3;
use pwdensity::PWDensity;
use rgtransform::RGTransform;
use types::c64;

/// Every functional. Adding a scheme to `XcScheme` makes the `match` below fail to
/// compile until the new scheme is listed here too.
fn all_schemes() -> Vec<XcScheme> {
    use XcScheme::*;
    let all = vec![LdaPz, LsdaPz, Pbe, Hse06];
    for scheme in &all {
        match scheme {
            LdaPz | LsdaPz | Pbe | Hse06 => {}
        }
    }
    all
}

/// Whether the functional depends on the density gradient. A new functional must
/// be classified here.
fn uses_gradient(scheme: XcScheme) -> bool {
    match scheme {
        XcScheme::LdaPz | XcScheme::LsdaPz => false,
        XcScheme::Pbe | XcScheme::Hse06 => true,
    }
}

const SHAPE: [usize; 3] = [6, 6, 6];
const NPTS: usize = SHAPE[0] * SHAPE[1] * SHAPE[2];

/// Simple cubic cell, 8 bohr, with the FFT grid used by every test.
fn grid() -> (GVector, PWDensity, RGTransform) {
    let latt = lattice::Lattice::new(&[8.0, 0.0, 0.0], &[0.0, 8.0, 0.0], &[0.0, 0.0, 8.0]);
    let gvec = GVector::new(&latt, SHAPE[0], SHAPE[1], SHAPE[2]);
    let pwden = PWDensity::new(30.0, &gvec);
    let rgtrans = RGTransform::new(SHAPE[0], SHAPE[1], SHAPE[2]);
    (gvec, pwden, rgtrans)
}

/// A smooth periodic density around `mean`, plus `delta` times a second smooth
/// periodic field (used as the direction of a density change).
fn smooth_density(mean: f64, delta: f64) -> Vec<f64> {
    let mut rho = Vec::with_capacity(NPTS);
    let tau = 2.0 * std::f64::consts::PI;
    for i in 0..NPTS {
        // All three grid dimensions are equal, so this is smooth in any index order.
        let a = (i % SHAPE[0]) as f64 / SHAPE[0] as f64;
        let b = ((i / SHAPE[0]) % SHAPE[1]) as f64 / SHAPE[1] as f64;
        let c = (i / (SHAPE[0] * SHAPE[1])) as f64 / SHAPE[2] as f64;
        let shape = 0.004 * (tau * a).sin() + 0.003 * (tau * b).cos() + 0.002 * (tau * c).sin();
        let dir = (tau * a).cos() + 0.5 * (tau * (b + c)).sin();
        rho.push(mean + shape + delta * dir);
    }
    rho
}

fn to_array(v: &[f64]) -> Array3<c64> {
    Array3::from_vec(SHAPE, v.iter().map(|&x| c64::new(x, 0.0)).collect())
}

/// v_xc and eps_xc (energy per electron) for a spin-unpolarized density.
fn eval_nonspin(scheme: XcScheme, rho: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (gvec, pwden, rgtrans) = grid();
    let rho = RHOR::NonSpin(to_array(rho));
    let mut vxc = VXCR::NonSpin(Array3::new(SHAPE));
    let mut exc = Array3::<c64>::new(SHAPE);
    xc::new(scheme).potential_and_energy(&gvec, &pwden, &rgtrans, &rho, &mut vxc, &mut exc);

    let v = vxc
        .as_non_spin()
        .unwrap()
        .as_slice()
        .iter()
        .map(|z| z.re)
        .collect();
    let e = exc.as_slice().iter().map(|z| z.re).collect();
    (v, e)
}

/// v_xc for each spin and eps_xc for a spin-polarized density.
fn eval_spin(scheme: XcScheme, up: &[f64], dn: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (gvec, pwden, rgtrans) = grid();
    let rho = RHOR::Spin(to_array(up), to_array(dn));
    let mut vxc = VXCR::Spin(Array3::new(SHAPE), Array3::new(SHAPE));
    let mut exc = Array3::<c64>::new(SHAPE);
    xc::new(scheme).potential_and_energy(&gvec, &pwden, &rgtrans, &rho, &mut vxc, &mut exc);

    let (vu, vd) = vxc.as_spin().unwrap();
    let re = |a: &Array3<c64>| a.as_slice().iter().map(|z| z.re).collect::<Vec<f64>>();
    (re(vu), re(vd), re(&exc))
}

/// E_xc per grid point: mean of rho * eps_xc.
fn energy(rho: &[f64], exc: &[f64]) -> f64 {
    rho.iter().zip(exc).map(|(r, e)| r * e).sum::<f64>() / NPTS as f64
}

fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

#[test]
fn test_uniform_density_gives_uniform_negative_potential() {
    let rho = vec![0.02; NPTS];
    for scheme in all_schemes() {
        let (v, e) = eval_nonspin(scheme, &rho);
        let (vu, vd, es) = eval_spin(scheme, &vec![0.012; NPTS], &vec![0.008; NPTS]);

        for (name, values) in [
            ("v_xc", &v),
            ("eps_xc", &e),
            ("v_xc up", &vu),
            ("v_xc down", &vd),
            ("spin eps_xc", &es),
        ] {
            assert!(
                values.iter().all(|x| x.is_finite() && *x < 0.0),
                "{:?}: {} is not finite and negative for a uniform density",
                scheme,
                name
            );
            assert!(
                max_diff(values, &vec![values[0]; NPTS]) < 1e-12,
                "{:?}: {} is not uniform for a uniform density",
                scheme,
                name
            );
        }
    }
}

#[test]
fn test_spin_unpolarized_limit_matches_nonspin() {
    // rho_up = rho_down = rho / 2 must give the spin-unpolarized result.
    let rho = smooth_density(0.03, 0.0);
    let half: Vec<f64> = rho.iter().map(|r| 0.5 * r).collect();

    for scheme in all_schemes() {
        let (v, e) = eval_nonspin(scheme, &rho);
        let (vu, vd, es) = eval_spin(scheme, &half, &half);

        assert!(max_diff(&vu, &vd) < 1e-12, "{:?}: v_up != v_down", scheme);
        assert!(
            max_diff(&vu, &v) < 1e-8,
            "{:?}: spin v_xc differs from nonspin by {}",
            scheme,
            max_diff(&vu, &v)
        );
        assert!(
            max_diff(&es, &e) < 1e-12,
            "{:?}: spin eps_xc differs from nonspin by {}",
            scheme,
            max_diff(&es, &e)
        );
    }
}

#[test]
fn test_potential_is_the_derivative_of_the_energy() {
    // dE_xc/d(alpha) for rho + alpha * delta must equal the integral of
    // v_xc * delta (spin-unpolarized), and of v_up * delta (spin-polarized, with
    // only the up density changed). This is what keeps forces consistent with
    // energies.
    let alpha = 1e-4;
    let delta = smooth_density(0.0, 0.01);
    let fd = |e_plus: f64, e_minus: f64| (e_plus - e_minus) / (2.0 * alpha);
    let shifted = |rho: &[f64], d: &[f64], s: f64| -> Vec<f64> {
        rho.iter().zip(d).map(|(r, x)| r + s * x).collect()
    };

    for scheme in all_schemes() {
        // spin-unpolarized
        let rho = smooth_density(0.03, 0.0);
        let (v, _) = eval_nonspin(scheme, &rho);
        let plus = shifted(&rho, &delta, alpha);
        let minus = shifted(&rho, &delta, -alpha);
        let (_, e_plus) = eval_nonspin(scheme, &plus);
        let (_, e_minus) = eval_nonspin(scheme, &minus);
        let numeric = fd(energy(&plus, &e_plus), energy(&minus, &e_minus));
        let analytic = v.iter().zip(&delta).map(|(a, b)| a * b).sum::<f64>() / NPTS as f64;
        let rel = (numeric - analytic).abs() / numeric.abs();
        assert!(
            rel < 5e-3,
            "{:?} nonspin: dE/dalpha = {:e}, integral v*delta = {:e} (rel. error {:e})",
            scheme,
            numeric,
            analytic,
            rel
        );

        // spin-polarized (zeta 0.2 and 0.86): change only the up density. Both spin
        // densities are fractions of one positive density, so neither goes negative.
        let base = smooth_density(0.03, 0.0);
        for (frac_up, frac_dn) in [(0.6, 0.4), (0.93, 0.07)] {
            let up: Vec<f64> = base.iter().map(|r| frac_up * r).collect();
            let dn: Vec<f64> = base.iter().map(|r| frac_dn * r).collect();
            let (vu, _, _) = eval_spin(scheme, &up, &dn);
            let up_plus = shifted(&up, &delta, alpha);
            let up_minus = shifted(&up, &delta, -alpha);
            let (_, _, e_plus) = eval_spin(scheme, &up_plus, &dn);
            let (_, _, e_minus) = eval_spin(scheme, &up_minus, &dn);
            let total = |u: &[f64]| -> Vec<f64> { u.iter().zip(&dn).map(|(a, b)| a + b).collect() };
            let numeric = fd(
                energy(&total(&up_plus), &e_plus),
                energy(&total(&up_minus), &e_minus),
            );
            let analytic = vu.iter().zip(&delta).map(|(a, b)| a * b).sum::<f64>() / NPTS as f64;
            let rel = (numeric - analytic).abs() / numeric.abs();
            assert!(
                rel < 5e-3,
                "{:?} spin ({}, {}): dE/dalpha = {:e}, integral v_up*delta = {:e} (rel. error {:e})",
                scheme,
                frac_up,
                frac_dn,
                numeric,
                analytic,
                rel
            );
        }
    }
}

#[test]
fn test_gradient_stress_correction() {
    // Zero for every functional when the density is uniform, and zero for any
    // density when the functional does not use the gradient.
    let (gvec, pwden, rgtrans) = grid();
    let uniform = to_array(&vec![0.02; NPTS]);
    let rho = smooth_density(0.03, 0.0);
    let varying = to_array(&rho);
    let half_varying = to_array(&rho.iter().map(|r| 0.5 * r).collect::<Vec<f64>>());
    let max_abs = |m: &types::Matrix<f64>| m.iter().map(|x| x.abs()).fold(0.0, f64::max);

    for scheme in all_schemes() {
        let xc = xc::new(scheme);

        let s = xc.stress_correction_nonspin(&gvec, &pwden, &rgtrans, &uniform);
        assert!(
            max_abs(&s) < 1e-12,
            "{:?}: nonzero stress correction for a uniform density",
            scheme
        );

        let s = xc.stress_correction_nonspin(&gvec, &pwden, &rgtrans, &varying);
        let s_spin =
            xc.stress_correction_spin(&gvec, &pwden, &rgtrans, &half_varying, &half_varying);
        if uses_gradient(scheme) {
            assert!(
                max_abs(&s) > 1e-12,
                "{:?}: no gradient stress correction",
                scheme
            );
            // spin-unpolarized limit (equal up to finite-difference noise)
            let diff = (&s - &s_spin).iter().map(|x| x.abs()).fold(0.0, f64::max);
            assert!(
                diff < 1e-6 * max_abs(&s),
                "{:?}: spin stress correction differs from nonspin by {} (max entry {})",
                scheme,
                diff,
                max_abs(&s)
            );
        } else {
            assert!(
                max_abs(&s) == 0.0,
                "{:?}: LDA stress correction is not zero",
                scheme
            );
            assert!(
                max_abs(&s_spin) == 0.0,
                "{:?}: LSDA stress correction is not zero",
                scheme
            );
        }
    }
}

#[test]
fn test_fully_polarized_density_gives_finite_potentials() {
    // rho_dn = 0 everywhere (a fully polarized starting density). Both potentials
    // must stay finite and moderate, or the down-spin bands could never fill.
    let up = smooth_density(0.03, 0.0);
    let dn = vec![0.0; NPTS];
    for scheme in all_schemes() {
        let (vu, vd, es) = eval_spin(scheme, &up, &dn);
        for (name, values) in [("v_xc up", &vu), ("v_xc down", &vd), ("eps_xc", &es)] {
            assert!(
                values.iter().all(|x| x.is_finite() && x.abs() < 1.0),
                "{:?}: {} is not finite and below 1 Ha for a fully polarized density",
                scheme,
                name
            );
        }
    }
}
