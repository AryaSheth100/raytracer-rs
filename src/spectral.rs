//! Hero-wavelength spectral rendering support (Wilkie et al. 2014).
//!
//! Each path carries **three** wavelengths: a hero λ₀ drawn from a visible-range
//! importance distribution and two companions at rotated sample positions (u + 1/3,
//! u + 2/3). The three spectral radiance values travel in the same `Color` slots the RGB
//! integrator uses, so the transport code (NEE, MIS, fog, Russian roulette) is shared
//! unchanged; only the places where colour *enters* a path (albedos, emission, environment,
//! fog albedo) convert RGB to spectral values with [`Wavelengths::upsample`].
//!
//! Dispersive glass (Cauchy IOR, [`cauchy_ior`]) bends each wavelength differently, so at
//! such a vertex the companions are terminated and the hero continues with weight 3
//! ([`Wavelengths`] holds the bookkeeping); the estimator stays unbiased.
//!
//! RGB → spectrum uses Smits' (1999) seven-basis method; spectrum → RGB uses the CIE 1931
//! observer (Wyman, Sloan & Shirley 2013 multi-lobe fit) and the sRGB matrix, white-balanced
//! so that a flat unit spectrum maps exactly to RGB (1, 1, 1). A white light therefore stays
//! white, and scenes without dispersion render (nearly) the same as in RGB mode.

use crate::vec3::Color;
use std::sync::OnceLock;

/// Wavelength range covered by the sampling distribution (nm).
pub const LAMBDA_MIN: f64 = 360.0;
pub const LAMBDA_MAX: f64 = 830.0;
/// Number of wavelengths carried per path.
pub const N_LAMBDA: usize = 3;
/// Reference wavelength for a material's nominal IOR (sodium d-line, µm).
pub const LAMBDA_D_UM: f64 = 0.5876;

/// Sample a wavelength from pbrt-v4's visible-light distribution, pdf ∝ sech²(0.0072 (λ − 538)),
/// which follows the luminance response and keeps colour noise low.
pub fn sample_visible(u: f64) -> f64 {
    538.0 - 138.888889 * (0.85691062 - 1.82750197 * u).atanh()
}

/// Density of [`sample_visible`] on [`LAMBDA_MIN`, `LAMBDA_MAX`].
pub fn visible_pdf(lambda: f64) -> f64 {
    if !(LAMBDA_MIN..=LAMBDA_MAX).contains(&lambda) {
        return 0.0;
    }
    let c = (0.0072 * (lambda - 538.0)).cosh();
    0.0039398042 / (c * c)
}

/// Asymmetric Gaussian lobe of the Wyman et al. fit (`t1`, `t2` are inverse widths).
fn lobe(x: f64, mu: f64, t1: f64, t2: f64) -> f64 {
    let t = (x - mu) * if x < mu { t1 } else { t2 };
    (-0.5 * t * t).exp()
}

/// CIE 1931 2° colour matching functions x̄, ȳ, z̄ at `lambda` nm (Wyman, Sloan & Shirley 2013).
pub fn cie_xyz(lambda: f64) -> [f64; 3] {
    let x = 1.056 * lobe(lambda, 599.8, 0.0264, 0.0323) + 0.362 * lobe(lambda, 442.0, 0.0624, 0.0374)
        - 0.065 * lobe(lambda, 501.1, 0.0490, 0.0382);
    let y = 0.821 * lobe(lambda, 568.8, 0.0213, 0.0247) + 0.286 * lobe(lambda, 530.9, 0.0613, 0.0322);
    let z = 1.217 * lobe(lambda, 437.0, 0.0845, 0.0278) + 0.681 * lobe(lambda, 459.0, 0.0385, 0.0725);
    [x, y, z]
}

/// Linear sRGB (D65) from CIE XYZ.
const XYZ_TO_SRGB: [[f64; 3]; 3] = [
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252],
];

/// Matrix taking CMF values (x̄, ȳ, z̄)(λ) to the per-wavelength RGB weight, normalised so
/// that ∫ weight(λ) dλ over [`LAMBDA_MIN`, `LAMBDA_MAX`] = (1, 1, 1): a flat unit spectrum is
/// RGB white. Computed once by numerical integration (1/4 nm steps).
pub fn xyz_to_rgb_weight_matrix() -> &'static [[f64; 3]; 3] {
    static M: OnceLock<[[f64; 3]; 3]> = OnceLock::new();
    M.get_or_init(|| {
        let steps = ((LAMBDA_MAX - LAMBDA_MIN) * 4.0) as usize;
        let dl = (LAMBDA_MAX - LAMBDA_MIN) / steps as f64;
        let mut integ = [0.0f64; 3];
        for i in 0..steps {
            let xyz = cie_xyz(LAMBDA_MIN + (i as f64 + 0.5) * dl);
            for k in 0..3 {
                integ[k] += xyz[k] * dl;
            }
        }
        let mut m = [[0.0; 3]; 3];
        for r in 0..3 {
            let white: f64 = (0..3).map(|c| XYZ_TO_SRGB[r][c] * integ[c]).sum();
            for c in 0..3 {
                m[r][c] = XYZ_TO_SRGB[r][c] / white;
            }
        }
        m
    })
}

/// RGB weight of a unit of spectral radiance at `lambda` (integrates to (1,1,1)).
pub fn rgb_weight(lambda: f64) -> Color {
    let m = xyz_to_rgb_weight_matrix();
    let xyz = cie_xyz(lambda);
    let row = |r: usize| m[r][0] * xyz[0] + m[r][1] * xyz[1] + m[r][2] * xyz[2];
    Color::new(row(0), row(1), row(2))
}

/// Smits (1999) basis spectra: 10 bins spanning 380–720 nm.
/// Order: white, cyan, magenta, yellow, red, green, blue.
pub const SMITS_BASIS: [[f64; 10]; 7] = [
    [1.0000, 1.0000, 0.9999, 0.9993, 0.9992, 0.9998, 1.0000, 1.0000, 1.0000, 1.0000],
    [0.9710, 0.9426, 1.0007, 1.0007, 1.0007, 1.0007, 0.1564, 0.0000, 0.0000, 0.0000],
    [1.0000, 1.0000, 0.9685, 0.2229, 0.0000, 0.0458, 0.8369, 1.0000, 1.0000, 0.9959],
    [0.0001, 0.0000, 0.1088, 0.6651, 1.0000, 1.0000, 0.9996, 0.9586, 0.9685, 0.9840],
    [0.1012, 0.0515, 0.0000, 0.0000, 0.0000, 0.0000, 0.8325, 1.0149, 1.0149, 1.0149],
    [0.0000, 0.0000, 0.0273, 0.7937, 1.0000, 0.9418, 0.1719, 0.0000, 0.0000, 0.0025],
    [1.0000, 1.0000, 0.8916, 0.3323, 0.0000, 0.0000, 0.0003, 0.0369, 0.0483, 0.0496],
];
pub const SMITS_LAMBDA_MIN: f64 = 380.0;
pub const SMITS_LAMBDA_MAX: f64 = 720.0;

/// Evaluate all seven Smits basis spectra at `lambda` (linear between bin centres,
/// clamped outside the table).
pub fn smits_basis_at(lambda: f64) -> [f64; 7] {
    let w = (SMITS_LAMBDA_MAX - SMITS_LAMBDA_MIN) / 10.0;
    let x = ((lambda - SMITS_LAMBDA_MIN) / w - 0.5).clamp(0.0, 9.0);
    let i0 = (x.floor() as usize).min(8);
    let f = x - i0 as f64;
    let mut out = [0.0; 7];
    for (k, o) in out.iter_mut().enumerate() {
        *o = SMITS_BASIS[k][i0] * (1.0 - f) + SMITS_BASIS[k][i0 + 1] * f;
    }
    out
}

/// Smits' RGB → spectrum (one wavelength) given the basis values at that wavelength.
/// Colours with a component above 1 (emission) are scaled into [0, 1] and back.
pub fn smits_value(c: Color, b: &[f64; 7]) -> f64 {
    let (r, g, bl) = (c.x.max(0.0), c.y.max(0.0), c.z.max(0.0));
    let m = r.max(g).max(bl);
    if m <= 0.0 {
        return 0.0;
    }
    let s = if m > 1.0 { m } else { 1.0 };
    let (r, g, bl) = (r / s, g / s, bl / s);
    let [white, cyan, magenta, yellow, red, green, blue] = *b;
    let v = if r <= g && r <= bl {
        r * white
            + if g <= bl {
                (g - r) * cyan + (bl - g) * blue
            } else {
                (bl - r) * cyan + (g - bl) * green
            }
    } else if g <= r && g <= bl {
        g * white
            + if r <= bl {
                (r - g) * magenta + (bl - r) * blue
            } else {
                (bl - g) * magenta + (r - bl) * red
            }
    } else {
        bl * white
            + if r <= g {
                (r - bl) * yellow + (g - r) * green
            } else {
                (g - bl) * yellow + (r - g) * red
            }
    };
    (v * s).max(0.0)
}

/// Cauchy dispersion: n(λ) = ior + B (1/λ² − 1/λ_d²), λ in µm, `ior` given at λ_d.
pub fn cauchy_ior(ior: f64, b: f64, lambda_nm: f64) -> f64 {
    let l = lambda_nm * 1e-3;
    ior + b * (1.0 / (l * l) - 1.0 / (LAMBDA_D_UM * LAMBDA_D_UM))
}

/// Sellmeier equation: n²(λ) = 1 + Σ Bᵢ λ² / (λ² − Cᵢ), λ in µm, Cᵢ in µm².
pub fn sellmeier_ior(b: [f64; 3], c: [f64; 3], lambda_nm: f64) -> f64 {
    let l2 = (lambda_nm * 1e-3).powi(2);
    (1.0 + (0..3).map(|i| b[i] * l2 / (l2 - c[i])).sum::<f64>()).sqrt()
}

/// Least-squares fit of a Sellmeier glass to the two-term Cauchy form the renderer uses,
/// n(λ) ≈ A + B/λ², over 400–700 nm. Returns (n at λ_d, B) = (`ior`, `dispersion`) and the
/// largest absolute IOR error of the fit over that range.
pub fn cauchy_from_sellmeier(b: [f64; 3], c: [f64; 3]) -> (f64, f64, f64) {
    let samples: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let l = 400.0 + 5.0 * i as f64;
            (1.0 / (l * 1e-3).powi(2), sellmeier_ior(b, c, l))
        })
        .collect();
    let n = samples.len() as f64;
    let (sx, sy) = samples.iter().fold((0.0, 0.0), |(a, b), (x, y)| (a + x, b + y));
    let (sxx, sxy) = samples.iter().fold((0.0, 0.0), |(a, b), (x, y)| (a + x * x, b + x * y));
    let slope = (n * sxy - sx * sy) / (n * sxx - sx * sx);
    let a = (sy - slope * sx) / n;
    let err = samples.iter().map(|(x, y)| (a + slope * x - y).abs()).fold(0.0, f64::max);
    let ior_d = a + slope / (LAMBDA_D_UM * LAMBDA_D_UM);
    (ior_d, slope, err)
}

/// The three wavelengths of one path, their sampling densities and Smits basis values.
#[derive(Clone, Copy, Debug)]
pub struct Wavelengths {
    pub lambda: [f64; N_LAMBDA],
    pub pdf: [f64; N_LAMBDA],
    basis: [[f64; 7]; N_LAMBDA],
}

impl Wavelengths {
    /// Hero wavelength at `u`, companions at `u + 1/3` and `u + 2/3` (each marginally
    /// distributed by [`visible_pdf`]).
    pub fn sample(u: f64) -> Self {
        let mut lambda = [0.0; N_LAMBDA];
        let mut pdf = [0.0; N_LAMBDA];
        let mut basis = [[0.0; 7]; N_LAMBDA];
        for i in 0..N_LAMBDA {
            let ui = (u + i as f64 / N_LAMBDA as f64).fract();
            let l = sample_visible(ui).clamp(LAMBDA_MIN, LAMBDA_MAX);
            lambda[i] = l;
            pdf[i] = visible_pdf(l);
            basis[i] = smits_basis_at(l);
        }
        Self { lambda, pdf, basis }
    }

    /// RGB colour → spectral values at the three wavelengths.
    #[inline]
    pub fn upsample(&self, c: Color) -> Color {
        Color::new(
            smits_value(c, &self.basis[0]),
            smits_value(c, &self.basis[1]),
            smits_value(c, &self.basis[2]),
        )
    }

    /// Spectral radiance samples → linear RGB estimate: (1/3) Σ L(λᵢ) w(λᵢ) / p(λᵢ).
    pub fn to_rgb(&self, l: Color) -> Color {
        let v = [l.x, l.y, l.z];
        let mut out = Color::default();
        for i in 0..N_LAMBDA {
            if self.pdf[i] > 0.0 && v[i] != 0.0 {
                out += rgb_weight(self.lambda[i]) * (v[i] / (self.pdf[i] * N_LAMBDA as f64));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn integrate(f: impl Fn(f64) -> f64) -> f64 {
        let n = 4700;
        let dl = (LAMBDA_MAX - LAMBDA_MIN) / n as f64;
        (0..n).map(|i| f(LAMBDA_MIN + (i as f64 + 0.5) * dl) * dl).sum()
    }

    #[test]
    fn visible_sampling_pdf_is_normalised_and_consistent() {
        let total = integrate(visible_pdf);
        assert!((total - 1.0).abs() < 2e-3, "pdf integrates to {total}");
        // Inverse-CDF check: fraction of samples below λ matches ∫pdf.
        for &l in &[450.0, 538.0, 620.0] {
            let n = 20000;
            let below = (0..n).filter(|&i| sample_visible((i as f64 + 0.5) / n as f64) < l).count();
            let cdf = integrate(|x| if x < l { visible_pdf(x) } else { 0.0 });
            assert!((below as f64 / n as f64 - cdf).abs() < 3e-3, "λ={l}");
        }
        // The analytic inverse reaches ~360.2 / 830.2 nm at the ends (`sample` clamps).
        assert!(sample_visible(0.0) >= LAMBDA_MIN - 0.5 && sample_visible(1.0 - 1e-12) <= LAMBDA_MAX + 0.5);
    }

    #[test]
    fn cie_fit_matches_reference_integrals_and_peaks() {
        // CIE 1931: ∫ȳ ≈ 106.86 nm, and x̄, z̄ integrate to about the same (equal-energy white).
        let [ix, iy, iz] = [0, 1, 2].map(|k| integrate(|l| cie_xyz(l)[k]));
        assert!((iy - 106.86).abs() / 106.86 < 0.01, "∫ȳ = {iy}");
        assert!((ix - iy).abs() / iy < 0.02 && (iz - iy).abs() / iy < 0.02, "{ix} {iy} {iz}");
        // ȳ peaks near 555 nm with value ≈ 1.
        let y555 = cie_xyz(555.0)[1];
        assert!((y555 - 1.0).abs() < 0.03, "ȳ(555) = {y555}");
    }

    #[test]
    fn flat_spectrum_is_rgb_white() {
        let w = [0, 1, 2].map(|k| integrate(|l| [rgb_weight(l).x, rgb_weight(l).y, rgb_weight(l).z][k]));
        for v in w {
            assert!((v - 1.0).abs() < 1e-3, "{w:?}");
        }
    }

    /// RGB → Smits spectrum → RGB reproduces colours; greys and white exactly (they are
    /// nearly flat spectra, error < 0.1%), typical colours within 2%, pure primaries within 4%.
    #[test]
    fn smits_round_trip() {
        let round_trip = |c: Color| -> Color {
            let n = 4700;
            let dl = (LAMBDA_MAX - LAMBDA_MIN) / n as f64;
            let mut out = Color::default();
            for i in 0..n {
                let l = LAMBDA_MIN + (i as f64 + 0.5) * dl;
                out += rgb_weight(l) * (smits_value(c, &smits_basis_at(l)) * dl);
            }
            out
        };
        let cases = [
            (Color::new(1.0, 1.0, 1.0), 0.002),
            (Color::new(0.5, 0.5, 0.5), 0.002),
            (Color::new(0.8, 0.3, 0.2), 0.02),
            (Color::new(0.2, 0.6, 0.3), 0.02),
            (Color::new(0.1, 0.2, 0.7), 0.02),
            (Color::new(1.0, 0.0, 0.0), 0.04),
            (Color::new(0.0, 1.0, 0.0), 0.04),
            (Color::new(0.0, 0.0, 1.0), 0.04),
            (Color::new(17.0, 12.0, 4.0), 0.01 * 17.0),
        ];
        for (c, tol) in cases {
            let r = round_trip(c);
            let err = (r.x - c.x).abs().max((r.y - c.y).abs()).max((r.z - c.z).abs());
            assert!(err <= tol, "{c:?} -> {r:?} (err {err:.4})");
        }
    }

    /// Hero-wavelength estimator: averaging `to_rgb(upsample(c))` over many wavelength
    /// samples converges to the round-tripped colour (unbiased in λ).
    #[test]
    fn hero_estimator_is_unbiased() {
        let c = Color::new(0.9, 0.4, 0.1);
        let n = 30000;
        let mut acc = Color::default();
        for i in 0..n {
            let wl = Wavelengths::sample((i as f64 + 0.5) / n as f64);
            acc += wl.to_rgb(wl.upsample(c));
        }
        let mean = acc / n as f64;
        assert!((mean.x - c.x).abs() < 0.06 && (mean.y - c.y).abs() < 0.06 && (mean.z - c.z).abs() < 0.06, "{mean:?}");
    }

    /// Schott N-BK7 Sellmeier data: n_d = 1.5168, n_F − n_C = 0.00805; the two-term Cauchy
    /// fit reproduces it to < 3e-4 over 400–700 nm.
    #[test]
    fn sellmeier_bk7_fits_cauchy() {
        let b = [1.03961212, 0.231792344, 1.01046945];
        let c = [0.00600069867, 0.0200179144, 103.560653];
        assert!((sellmeier_ior(b, c, 587.56) - 1.5168).abs() < 1e-4);
        let (ior, disp, err) = cauchy_from_sellmeier(b, c);
        assert!((ior - 1.5168).abs() < 3e-4, "ior {ior}");
        assert!(err < 3e-4, "max fit error {err}");
        let dn = cauchy_ior(ior, disp, 486.13) - cauchy_ior(ior, disp, 656.27);
        assert!((dn - 0.00805).abs() < 3e-4, "n_F - n_C {dn} (B = {disp})");
    }

    #[test]
    fn cauchy_dispersion_orders_wavelengths() {
        let (n_blue, n_d, n_red) = (cauchy_ior(1.5, 0.01, 450.0), cauchy_ior(1.5, 0.01, 587.6), cauchy_ior(1.5, 0.01, 650.0));
        assert!((n_d - 1.5).abs() < 1e-9);
        assert!(n_blue > n_d && n_d > n_red, "{n_blue} {n_d} {n_red}");
        // BK7-like B = 0.0042: n(486.1) - n(656.3) ≈ 0.0080 (real BK7: 0.0081).
        let dn = cauchy_ior(1.5168, 0.0042, 486.1) - cauchy_ior(1.5168, 0.0042, 656.3);
        assert!((dn - 0.0080).abs() < 0.0006, "{dn}");
    }
}
