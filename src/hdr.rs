use crate::rng::Rng;
use crate::vec3::{Color, Vec3};
use std::f64::consts::{PI, TAU};
use std::path::Path;

/// Equirectangular HDR environment map with 2D piecewise-constant importance sampling.
#[derive(Clone, Debug)]
pub struct EnvMap {
    pub width: usize,
    pub height: usize,
    /// Linear RGB radiance per texel, row-major (top row = +Y zenith, bottom = -Y nadir).
    pub pixels: Vec<Color>,
    /// 2D density in `(u, v) in [0, 1)^2` per texel (`w / total_w * width * height`).
    pub p_uv: Vec<f64>,
    /// Marginal CDF over rows, length `height + 1`.
    pub marginal_cdf: Vec<f64>,
    /// Conditional CDFs per row, length `height * (width + 1)`.
    pub cond_cdf: Vec<f64>,
}

impl EnvMap {
    /// Load a Radiance `.hdr` (RGBE, uncompressed or adaptive RLE) file from disk.
    pub fn load_hdr(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("failed to read HDR file {}: {e}", path.display()))?;
        Self::parse_hdr(&bytes)
    }

    /// Parse Radiance `.hdr` bytes into an `EnvMap` with precomputed sampling CDFs.
    pub fn parse_hdr(bytes: &[u8]) -> Result<Self, String> {
        let mut pos = 0usize;
        let read_line = |pos: &mut usize| -> Result<String, String> {
            let start = *pos;
            while *pos < bytes.len() && bytes[*pos] != b'\n' {
                *pos += 1;
            }
            if *pos >= bytes.len() {
                return Err("unexpected EOF in HDR header".into());
            }
            let end = if *pos > start && bytes[*pos - 1] == b'\r' {
                *pos - 1
            } else {
                *pos
            };
            *pos += 1; // skip '\n'
            String::from_utf8(bytes[start..end].to_vec())
                .map_err(|e| format!("invalid UTF-8 in HDR header: {e}"))
        };

        let magic = read_line(&mut pos)?;
        if !magic.starts_with("#?RADIANCE") && !magic.starts_with("#?RGBE") {
            return Err(format!("invalid HDR magic header: {magic:?}"));
        }

        let mut exposure = 1.0f64;
        loop {
            let line = read_line(&mut pos)?;
            if line.is_empty() {
                break;
            }
            if let Some(rest) = line.strip_prefix("EXPOSURE=") {
                if let Ok(v) = rest.trim().parse::<f64>() {
                    if v > 0.0 && v.is_finite() {
                        exposure *= v;
                    }
                }
            } else if let Some(rest) = line.strip_prefix("FORMAT=") {
                let fmt = rest.trim();
                if fmt != "32-bit_rle_rgbe" {
                    return Err(format!("unsupported HDR format: {fmt}"));
                }
            }
        }

        let res_line = read_line(&mut pos)?;
        let tokens: Vec<&str> = res_line.split_whitespace().collect();
        if tokens.len() != 4 {
            return Err(format!("invalid HDR resolution line: {res_line:?}"));
        }
        let y_sign = tokens[0];
        let height: usize = tokens[1]
            .parse()
            .map_err(|e| format!("invalid HDR height: {e}"))?;
        let x_sign = tokens[2];
        let width: usize = tokens[3]
            .parse()
            .map_err(|e| format!("invalid HDR width: {e}"))?;
        if width == 0 || height == 0 {
            return Err("HDR dimensions must be non-zero".into());
        }
        let flip_y = match y_sign {
            "-Y" => false,
            "+Y" => true,
            _ => return Err(format!("unsupported HDR Y axis: {y_sign}")),
        };
        let flip_x = match x_sign {
            "+X" => false,
            "-X" => true,
            _ => return Err(format!("unsupported HDR X axis: {x_sign}")),
        };

        let mut pixels = vec![Color::default(); width * height];
        let mut scanline = vec![0u8; width * 4];
        let inv_exposure = 1.0 / exposure;

        for row in 0..height {
            if pos + 4 > bytes.len() {
                return Err("unexpected EOF reading HDR scanline".into());
            }
            let b0 = bytes[pos];
            let b1 = bytes[pos + 1];
            let b2 = bytes[pos + 2];
            let b3 = bytes[pos + 3];

            let is_new_rle = (8..=32767).contains(&width)
                && b0 == 2
                && b1 == 2
                && (((b2 as usize) << 8) | (b3 as usize)) == width;

            if is_new_rle {
                pos += 4;
                for ch in 0..4 {
                    let mut x = 0usize;
                    while x < width {
                        if pos >= bytes.len() {
                            return Err("unexpected EOF inside RLE scanline".into());
                        }
                        let code = bytes[pos] as usize;
                        pos += 1;
                        if code > 128 {
                            let count = code - 128;
                            if pos >= bytes.len() || x + count > width {
                                return Err("corrupt HDR RLE run".into());
                            }
                            let val = bytes[pos];
                            pos += 1;
                            for k in 0..count {
                                scanline[(x + k) * 4 + ch] = val;
                            }
                            x += count;
                        } else {
                            if code == 0 || pos + code > bytes.len() || x + code > width {
                                return Err("corrupt HDR RLE literal".into());
                            }
                            for k in 0..code {
                                scanline[(x + k) * 4 + ch] = bytes[pos + k];
                            }
                            pos += code;
                            x += code;
                        }
                    }
                }
            } else {
                let needed = width * 4;
                if pos + needed > bytes.len() {
                    return Err("unexpected EOF in uncompressed RGBE scanline".into());
                }
                scanline.copy_from_slice(&bytes[pos..pos + needed]);
                pos += needed;
            }

            let dst_y = if flip_y { height - 1 - row } else { row };
            for x in 0..width {
                let r = scanline[x * 4];
                let g = scanline[x * 4 + 1];
                let b = scanline[x * 4 + 2];
                let e = scanline[x * 4 + 3];
                let c = rgbe_to_color(r, g, b, e) * inv_exposure;
                let dst_x = if flip_x { width - 1 - x } else { x };
                pixels[dst_y * width + dst_x] = c;
            }
        }

        Ok(Self::from_pixels(width, height, pixels))
    }

    /// Construct an `EnvMap` from linear RGB pixels and build 2D marginal/conditional CDFs.
    pub fn from_pixels(width: usize, height: usize, pixels: Vec<Color>) -> Self {
        assert_eq!(pixels.len(), width * height);
        let mut weights = vec![0.0f64; width * height];
        let mut row_sums = vec![0.0f64; height];

        for iy in 0..height {
            let theta = PI * (iy as f64 + 0.5) / height as f64;
            let sin_theta = theta.sin().max(1e-8);
            let mut r_sum = 0.0;
            for ix in 0..width {
                let c = pixels[iy * width + ix];
                let luma = (0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z).max(0.0);
                let w = luma * sin_theta;
                weights[iy * width + ix] = w;
                r_sum += w;
            }
            row_sums[iy] = r_sum;
        }

        let total_sum: f64 = row_sums.iter().sum();
        let mut marginal_cdf = vec![0.0f64; height + 1];
        let mut cond_cdf = vec![0.0f64; height * (width + 1)];
        let mut p_uv = vec![0.0f64; width * height];

        if total_sum <= 0.0 {
            // Black map fallback: uniform distribution in (u, v)
            for iy in 0..height {
                marginal_cdf[iy + 1] = (iy + 1) as f64 / height as f64;
                let row_off = iy * (width + 1);
                for ix in 0..width {
                    cond_cdf[row_off + ix + 1] = (ix + 1) as f64 / width as f64;
                    p_uv[iy * width + ix] = 1.0;
                }
            }
        } else {
            let mut m_acc = 0.0;
            for iy in 0..height {
                m_acc += row_sums[iy] / total_sum;
                marginal_cdf[iy + 1] = m_acc;

                let row_off = iy * (width + 1);
                if row_sums[iy] <= 0.0 {
                    for ix in 0..width {
                        cond_cdf[row_off + ix + 1] = (ix + 1) as f64 / width as f64;
                    }
                } else {
                    let mut c_acc = 0.0;
                    for ix in 0..width {
                        let w = weights[iy * width + ix];
                        c_acc += w / row_sums[iy];
                        cond_cdf[row_off + ix + 1] = c_acc;
                        p_uv[iy * width + ix] = (w / total_sum) * (width * height) as f64;
                    }
                    cond_cdf[row_off + width] = 1.0;
                }
            }
            marginal_cdf[height] = 1.0;
        }

        Self {
            width,
            height,
            pixels,
            p_uv,
            marginal_cdf,
            cond_cdf,
        }
    }

    #[inline]
    pub fn dir_to_uv(dir: Vec3) -> (f64, f64, f64) {
        let cos_theta = dir.y.clamp(-1.0, 1.0);
        let theta = cos_theta.acos();
        let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
        let mut phi = dir.z.atan2(dir.x);
        if phi < 0.0 {
            phi += TAU;
        }
        let u = (phi / TAU).clamp(0.0, 0.999999999999);
        let v = (theta / PI).clamp(0.0, 0.999999999999);
        (u, v, sin_theta)
    }

    #[inline]
    pub fn uv_to_dir(u: f64, v: f64) -> (Vec3, f64) {
        let phi = u * TAU;
        let theta = v * PI;
        let sin_theta = theta.sin();
        let dir = Vec3::new(sin_theta * phi.cos(), theta.cos(), sin_theta * phi.sin());
        (dir, sin_theta)
    }

    /// Equirectangular bilinear radiance lookup for unit direction `dir`.
    pub fn eval(&self, dir: Vec3) -> Color {
        let (u, v, _) = Self::dir_to_uv(dir);
        let fx = u * self.width as f64 - 0.5;
        let fy = v * self.height as f64 - 0.5;
        let x0 = fx.floor() as isize;
        let y0 = fy.floor() as isize;
        let tx = fx - x0 as f64;
        let ty = fy - y0 as f64;

        let ix0 = x0.rem_euclid(self.width as isize) as usize;
        let ix1 = (ix0 + 1) % self.width;
        let iy0 = y0.clamp(0, self.height as isize - 1) as usize;
        let iy1 = (iy0 + 1).min(self.height - 1);

        let c00 = self.pixels[iy0 * self.width + ix0];
        let c10 = self.pixels[iy0 * self.width + ix1];
        let c01 = self.pixels[iy1 * self.width + ix0];
        let c11 = self.pixels[iy1 * self.width + ix1];

        let top = c00 * (1.0 - tx) + c10 * tx;
        let bot = c01 * (1.0 - tx) + c11 * tx;
        top * (1.0 - ty) + bot * ty
    }

    /// Solid-angle PDF for sampling direction `dir` (unit vector).
    pub fn pdf(&self, dir: Vec3) -> f64 {
        let (u, v, sin_theta) = Self::dir_to_uv(dir);
        if sin_theta < 1e-8 {
            return 0.0;
        }
        let ix = ((u * self.width as f64) as usize).min(self.width - 1);
        let iy = ((v * self.height as f64) as usize).min(self.height - 1);
        self.p_uv[iy * self.width + ix] / (2.0 * PI * PI * sin_theta)
    }

    /// Importance-sample a direction `(dir, radiance, pdf)` from the 2D CDF.
    pub fn sample(&self, rng: &mut Rng) -> (Vec3, Color, f64) {
        let u1 = rng.next_f64().clamp(0.0, 0.999999999999);
        let u2 = rng.next_f64().clamp(0.0, 0.999999999999);
        let (iy, dv) = sample_cdf_slice(&self.marginal_cdf, u2);
        let row_off = iy * (self.width + 1);
        let (ix, du) = sample_cdf_slice(&self.cond_cdf[row_off..row_off + self.width + 1], u1);

        let u = (ix as f64 + du) / self.width as f64;
        let v = (iy as f64 + dv) / self.height as f64;
        let (dir, sin_theta) = Self::uv_to_dir(u, v);
        if sin_theta < 1e-8 {
            return (dir, self.eval(dir), 0.0);
        }
        let pdf = self.p_uv[iy * self.width + ix] / (2.0 * PI * PI * sin_theta);
        (dir, self.eval(dir), pdf)
    }
}

#[inline]
fn rgbe_to_color(r: u8, g: u8, b: u8, e: u8) -> Color {
    if e == 0 {
        return Color::default();
    }
    let scale = 2.0_f64.powi(e as i32 - 136);
    Color::new(r as f64 * scale, g as f64 * scale, b as f64 * scale)
}

#[inline]
fn sample_cdf_slice(cdf: &[f64], u: f64) -> (usize, f64) {
    let mut lo = 0usize;
    let mut hi = cdf.len() - 2;
    while lo < hi {
        let mid = (lo + hi + 1) >> 1;
        if cdf[mid] <= u {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let c0 = cdf[lo];
    let c1 = cdf[lo + 1];
    let du = if c1 > c0 {
        ((u - c0) / (c1 - c0)).clamp(0.0, 0.999999999999)
    } else {
        0.0
    };
    (lo, du)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_synthetic_rle_hdr() {
        // 8x2 HDR image using adaptive RLE ([2, 2, 0, 8]).
        let mut data = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 8\n".to_vec();
        // Row 0: 8 pixels of (R=128, G=64, B=0, E=128) => 0.5, 0.25, 0.0
        for _row in 0..2 {
            data.extend_from_slice(&[2, 2, 0, 8]);
            // R channel: RLE run of 8 x 128
            data.extend_from_slice(&[128 + 8, 128]);
            // G channel: RLE run of 8 x 64
            data.extend_from_slice(&[128 + 8, 64]);
            // B channel: literal 8 zeros
            data.push(8);
            data.extend_from_slice(&[0; 8]);
            // E channel: RLE run of 8 x 136 (2^(136-136) = 1.0)
            data.extend_from_slice(&[128 + 8, 136]);
        }
        let env = EnvMap::parse_hdr(&data).unwrap();
        assert_eq!(env.width, 8);
        assert_eq!(env.height, 2);
        for p in &env.pixels {
            assert!((p.x - 128.0).abs() < 1e-9);
            assert!((p.y - 64.0).abs() < 1e-9);
            assert!((p.z - 0.0).abs() < 1e-9);
        }
    }

    #[test]
    fn env_sample_pdf_matches_lookup_pdf_and_integrates_to_one() {
        let w = 32usize;
        let h = 16usize;
        let mut pixels = Vec::with_capacity(w * h);
        for iy in 0..h {
            for ix in 0..w {
                let v = ((ix + 1) as f64) * ((iy + 1) as f64);
                pixels.push(Color::new(v, 0.5 * v, 0.25 * v));
            }
        }
        let env = EnvMap::from_pixels(w, h, pixels);
        let mut rng = Rng::new(77);
        for _ in 0..2000 {
            let (dir, _, sample_pdf) = env.sample(&mut rng);
            let lookup_pdf = env.pdf(dir);
            assert!(
                (sample_pdf - lookup_pdf).abs() < 1e-9,
                "env pdf mismatch: sample={sample_pdf} vs lookup={lookup_pdf}"
            );
        }

        // Monte Carlo integral of pdf over the full sphere = 4*pi * E[pdf(uniform_dir)] ~ 1.0.
        let n = 100_000;
        let mut sum = 0.0;
        for _ in 0..n {
            let d = rng.unit_vector();
            sum += env.pdf(d);
        }
        let integral = (4.0 * PI) * sum / n as f64;
        assert!(
            (integral - 1.0).abs() < 0.02,
            "env pdf integral was {integral} (expected ~1.0)"
        );
    }

    #[test]
    fn env_bright_pixel_concentrates_samples() {
        let w = 32usize;
        let h = 16usize;
        let mut pixels = vec![Color::new(0.001, 0.001, 0.001); w * h];
        let target_x = 12;
        let target_y = 6;
        pixels[target_y * w + target_x] = Color::new(10_000.0, 10_000.0, 10_000.0);
        let env = EnvMap::from_pixels(w, h, pixels);
        let mut rng = Rng::new(99);
        let mut hits_on_bright = 0usize;
        let n = 5000;
        for _ in 0..n {
            let (dir, _, _) = env.sample(&mut rng);
            let (u, v, _) = EnvMap::dir_to_uv(dir);
            let ix = ((u * w as f64) as usize).min(w - 1);
            let iy = ((v * h as f64) as usize).min(h - 1);
            if ix == target_x && iy == target_y {
                hits_on_bright += 1;
            }
        }
        let frac = hits_on_bright as f64 / n as f64;
        assert!(
            frac > 0.95,
            "expected >95% of samples on bright texel, got {:.2}%",
            frac * 100.0
        );
    }

    #[test]
    fn load_bundled_polyhaven_hdr_if_present() {
        let path = Path::new("assets/venice_sunset_1k.hdr");
        if path.exists() {
            let env = EnvMap::load_hdr(path).expect("failed to parse venice_sunset_1k.hdr");
            assert_eq!(env.width, 1024);
            assert_eq!(env.height, 512);
            assert!(env.pixels.iter().all(|c| c.x.is_finite() && c.y.is_finite() && c.z.is_finite()));
        }
    }
}
