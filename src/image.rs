//! Zero-dependency image decoder (PNG, PPM, TGA) and bilinear texture sampler.

use crate::vec3::Color;
use std::path::Path;
use std::sync::OnceLock;

/// Decoded 8-bit sRGB RGBA texture stored in top-to-bottom row-major order.
/// How a bump texture perturbs the shading normal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BumpKind {
    /// Grayscale height map (OBJ `map_bump` / `bump`): the normal tilts against the height
    /// gradient, estimated with one-texel finite differences.
    Height,
    /// Tangent-space normal map (glTF `normalTexture`, OBJ `norm`), OpenGL convention
    /// (+X right, +Y up along increasing v, +Z out of the surface).
    Normal,
}

/// A bump/normal map attached to a material's base texture (see `Scene::texture_bumps`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BumpMap {
    /// Index of the bump/normal texture in the scene's texture list.
    pub tex: usize,
    pub kind: BumpKind,
    /// Height: gradient scale. Normal: scale of the tangent-space X/Y (glTF `scale`).
    pub strength: f64,
}

#[derive(Clone, Debug)]
pub struct Texture {
    pub width: usize,
    pub height: usize,
    /// Packed RGBA8 in sRGB color space, length `width * height * 4`.
    pub rgba_srgb: Vec<u8>,
}

/// Exact IEC 61966-2-1 sRGB byte -> linear `[0, 1]` lookup table.
fn srgb_lut() -> &'static [f64; 256] {
    static LUT: OnceLock<[f64; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0.0f64; 256];
        for (i, slot) in t.iter_mut().enumerate() {
            let s = i as f64 / 255.0;
            *slot = if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            };
        }
        t
    })
}

#[inline]
fn srgb_byte_to_linear(b: u8) -> f64 {
    srgb_lut()[b as usize]
}

impl Texture {
    /// Load a PNG, PPM (`P6`/`P3`), or TGA image from disk.
    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("failed to read texture {}: {e}", path.display()))?;
        Self::parse(&bytes, path)
    }

    /// Parse image bytes, dispatching by magic header or file extension.
    pub fn parse(bytes: &[u8], path_hint: &Path) -> Result<Self, String> {
        if bytes.starts_with(&[137, 80, 78, 71, 13, 10, 26, 10]) {
            return decode_png(bytes);
        }
        if bytes.starts_with(b"P6") || bytes.starts_with(b"P3") {
            return decode_ppm(bytes);
        }
        let ext = path_hint
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        if ext == "tga" {
            return decode_tga(bytes);
        }
        if ext == "ppm" {
            return decode_ppm(bytes);
        }
        if ext == "png" {
            return decode_png(bytes);
        }
        Err(format!(
            "unsupported texture format for {} (supported: PNG, PPM, TGA)",
            path_hint.display()
        ))
    }

    /// Create a texture directly from RGBA8 sRGB bytes.
    #[allow(dead_code)]
    pub fn from_rgba_srgb(width: usize, height: usize, rgba_srgb: Vec<u8>) -> Self {
        assert_eq!(rgba_srgb.len(), width * height * 4);
        Self {
            width,
            height,
            rgba_srgb,
        }
    }

    #[inline]
    fn texel_linear(&self, x: usize, y: usize) -> Color {
        let idx = (y * self.width + x) * 4;
        Color::new(
            srgb_byte_to_linear(self.rgba_srgb[idx]),
            srgb_byte_to_linear(self.rgba_srgb[idx + 1]),
            srgb_byte_to_linear(self.rgba_srgb[idx + 2]),
        )
    }

    #[inline]
    fn bilinear_coords(&self, u: f64, v: f64) -> (usize, usize, usize, usize, f64, f64) {
        let uw = u.rem_euclid(1.0);
        let vw = (1.0 - v).rem_euclid(1.0);

        let w = self.width as isize;
        let h = self.height as isize;
        let fx = uw * self.width as f64 - 0.5;
        let fy = vw * self.height as f64 - 0.5;
        let x0 = fx.floor() as isize;
        let y0 = fy.floor() as isize;
        let tx = fx - x0 as f64;
        let ty = fy - y0 as f64;

        let ix0 = x0.rem_euclid(w) as usize;
        let ix1 = (ix0 + 1) % self.width;
        let iy0 = y0.rem_euclid(h) as usize;
        let iy1 = (iy0 + 1) % self.height;
        (ix0, ix1, iy0, iy1, tx, ty)
    }

    /// Raw (not sRGB-decoded) bilinear sample in `[0, 1]`, for data textures such as normal
    /// and height maps. Channels are `[r, g, b, a]`; same wrapping and UV convention as
    /// [`Self::sample_bilinear`].
    pub fn sample_raw_bilinear(&self, u: f64, v: f64) -> [f64; 4] {
        let (ix0, ix1, iy0, iy1, tx, ty) = self.bilinear_coords(u, v);
        let px = |x: usize, y: usize| -> [f64; 4] {
            let o = (y * self.width + x) * 4;
            let p = &self.rgba_srgb[o..o + 4];
            [p[0] as f64 / 255.0, p[1] as f64 / 255.0, p[2] as f64 / 255.0, p[3] as f64 / 255.0]
        };
        let (c00, c10, c01, c11) = (px(ix0, iy0), px(ix1, iy0), px(ix0, iy1), px(ix1, iy1));
        let mut out = [0.0; 4];
        for k in 0..4 {
            let top = c00[k] + (c10[k] - c00[k]) * tx;
            let bot = c01[k] + (c11[k] - c01[k]) * tx;
            out[k] = top + (bot - top) * ty;
        }
        out
    }

    /// Bilinear texture lookup with `REPEAT` wrapping.
    /// `u, v` follow OBJ UV convention (`v = 0` at bottom, `v = 1` at top),
    /// matching top-down image storage via `v_img = 1.0 - v`.
    #[inline]
    pub fn sample_bilinear(&self, u: f64, v: f64) -> Color {
        let (ix0, ix1, iy0, iy1, tx, ty) = self.bilinear_coords(u, v);

        let c00 = self.texel_linear(ix0, iy0);
        let c10 = self.texel_linear(ix1, iy0);
        let c01 = self.texel_linear(ix0, iy1);
        let c11 = self.texel_linear(ix1, iy1);

        let top = c00 * (1.0 - tx) + c10 * tx;
        let bot = c01 * (1.0 - tx) + c11 * tx;
        top * (1.0 - ty) + bot * ty
    }

    #[inline]
    fn texel_alpha(&self, x: usize, y: usize) -> f64 {
        self.rgba_srgb[(y * self.width + x) * 4 + 3] as f64 / 255.0
    }

    /// Bilinear alpha lookup in `[0, 1]` (linear, matching `Rgba8UnormSrgb` alpha on GPU).
    #[inline]
    pub fn sample_alpha_bilinear(&self, u: f64, v: f64) -> f64 {
        let (ix0, ix1, iy0, iy1, tx, ty) = self.bilinear_coords(u, v);

        let a00 = self.texel_alpha(ix0, iy0);
        let a10 = self.texel_alpha(ix1, iy0);
        let a01 = self.texel_alpha(ix0, iy1);
        let a11 = self.texel_alpha(ix1, iy1);

        let top = a00 * (1.0 - tx) + a10 * tx;
        let bot = a01 * (1.0 - tx) + a11 * tx;
        top * (1.0 - ty) + bot * ty
    }

    /// Replace this texture's alpha channel with the scalar opacity from `mask`.
    pub fn apply_opacity_mask(&mut self, mask: &Texture) {
        let (w, h) = (self.width, self.height);
        parallel_rows(&mut self.rgba_srgb, w * 4, |y, row| {
            let my = (y * mask.height) / h;
            let mask_row = &mask.rgba_srgb[my * mask.width * 4..][..mask.width * 4];
            let opacity = |m: &[u8]| {
                if m[0] == m[1] && m[1] == m[2] {
                    m[0]
                } else {
                    (0.2126 * m[0] as f64 + 0.7152 * m[1] as f64 + 0.0722 * m[2] as f64)
                        .round()
                        .clamp(0.0, 255.0) as u8
                }
            };
            if mask.width == w {
                for (px, m) in row.as_chunks_mut::<4>().0.iter_mut().zip(mask_row.as_chunks::<4>().0) {
                    px[3] = opacity(m);
                }
            } else {
                for (x, px) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    px[3] = opacity(&mask_row[(x * mask.width) / w * 4..]);
                }
            }
        });
    }

    /// Construct a white RGB texture with alpha taken from a scalar opacity mask.
    pub fn from_opacity_mask(mask: &Texture) -> Self {
        let mut tex = Self {
            width: mask.width,
            height: mask.height,
            rgba_srgb: vec![255u8; mask.width * mask.height * 4],
        };
        tex.apply_opacity_mask(mask);
        tex
    }
}

// ---------------------------------------------------------------------------
// PNG decoder (RFC 1950 zlib + RFC 1951 DEFLATE + PNG scanline filters)
// ---------------------------------------------------------------------------

const PNG_SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
const MAX_CODE_LEN: usize = 15;

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline]
    fn fill(&mut self, needed: u32) {
        if self.bit_cnt >= needed {
            return;
        }
        if let Some(next) = self.data.get(self.byte_pos..self.byte_pos + 8) {
            // Top up to at least 56 bits at once.
            let word = u64::from_le_bytes(next.try_into().unwrap());
            let bytes = (63 - self.bit_cnt) / 8;
            self.bit_buf |= (word & (u64::MAX >> (64 - 8 * bytes))) << self.bit_cnt;
            self.byte_pos += bytes as usize;
            self.bit_cnt += 8 * bytes;
            return;
        }
        while self.bit_cnt < needed && self.byte_pos < self.data.len() {
            self.bit_buf |= (self.data[self.byte_pos] as u64) << self.bit_cnt;
            self.byte_pos += 1;
            self.bit_cnt += 8;
        }
    }

    #[inline]
    fn peek_bits(&mut self, n: u32) -> u32 {
        self.fill(n);
        (self.bit_buf & ((1u64 << n) - 1)) as u32
    }

    #[inline]
    fn consume(&mut self, n: u32) -> Result<(), String> {
        if self.bit_cnt < n {
            return Err("unexpected EOF in DEFLATE bitstream".into());
        }
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(())
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.fill(n);
        if self.bit_cnt < n {
            return Err("unexpected EOF in DEFLATE bitstream".into());
        }
        let v = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(v)
    }

    fn align_byte(&mut self) {
        let drop_bits = self.bit_cnt & 7;
        self.bit_buf >>= drop_bits;
        self.bit_cnt -= drop_bits;
    }

    fn read_aligned_u16_pair(&mut self) -> Result<(u16, u16), String> {
        self.align_byte();
        let lo = self.read_bits(16)? as u16;
        let hi = self.read_bits(16)? as u16;
        Ok((lo, hi))
    }

    fn copy_aligned_bytes(&mut self, len: usize, out: &mut Vec<u8>) -> Result<(), String> {
        self.align_byte();
        let mut remaining = len;
        while remaining > 0 && self.bit_cnt >= 8 {
            out.push((self.bit_buf & 0xff) as u8);
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
            remaining -= 1;
        }
        if self.byte_pos + remaining > self.data.len() {
            return Err("unexpected EOF in stored DEFLATE block".into());
        }
        out.extend_from_slice(&self.data[self.byte_pos..self.byte_pos + remaining]);
        self.byte_pos += remaining;
        Ok(())
    }
}

/// Codes up to `FAST_BITS` long are looked up directly. The rare longer ones are decoded
/// canonically (by length), so building the tables of a block stays cheap.
struct HuffTable {
    /// Entry format: `(symbol << 5) | bit_len` (0 = longer code or invalid).
    fast: [u16; 1 << FAST_BITS],
    /// Symbols ordered by code length, then value; and number of codes per length.
    symbols: [u16; 288],
    counts: [u16; MAX_CODE_LEN + 1],
}

const FAST_BITS: u32 = 10;

impl HuffTable {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; MAX_CODE_LEN + 1];
        for &l in lengths {
            if l as usize > MAX_CODE_LEN {
                return Err("Huffman code length exceeds 15".into());
            }
            counts[l as usize] += 1;
        }
        counts[0] = 0;
        let mut next_code = [0u32; MAX_CODE_LEN + 1];
        let mut offsets = [0usize; MAX_CODE_LEN + 1];
        for len in 1..=MAX_CODE_LEN {
            next_code[len] = (next_code[len - 1] + counts[len - 1] as u32) << 1;
            offsets[len] = offsets[len - 1] + counts[len - 1] as usize;
            if next_code[len] + counts[len] as u32 > 1 << len {
                return Err("over-subscribed Huffman code".into());
            }
        }

        let mut fast = [0u16; 1 << FAST_BITS];
        let mut symbols = [0u16; 288];
        for (sym, &l) in lengths.iter().enumerate() {
            let len = l as u32;
            if len == 0 {
                continue;
            }
            symbols[offsets[l as usize]] = sym as u16;
            offsets[l as usize] += 1;
            let code = next_code[l as usize];
            next_code[l as usize] += 1;
            if len <= FAST_BITS {
                // DEFLATE sends codes with the first bit lowest.
                let rev = (code.reverse_bits() >> (32 - len)) as usize;
                for slot in fast[rev..].iter_mut().step_by(1 << len) {
                    *slot = ((sym as u16) << 5) | len as u16;
                }
            }
        }
        Ok(Self { fast, symbols, counts })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> Result<u32, String> {
        let bits = br.peek_bits(MAX_CODE_LEN as u32);
        let entry = self.fast[(bits & ((1 << FAST_BITS) - 1)) as usize] as u32;
        if entry != 0 {
            br.consume(entry & 31)?;
            return Ok(entry >> 5);
        }
        self.decode_long(bits, br)
    }

    #[cold]
    fn decode_long(&self, bits: u32, br: &mut BitReader<'_>) -> Result<u32, String> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..=MAX_CODE_LEN {
            code |= ((bits >> (len - 1)) & 1) as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                br.consume(len as u32)?;
                return Ok(self.symbols[(index + code - first) as usize] as u32);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("invalid Huffman code in DEFLATE stream".into())
    }
}

fn fixed_huff_tables() -> (&'static HuffTable, &'static HuffTable) {
    static FIXED: OnceLock<(HuffTable, HuffTable)> = OnceLock::new();
    let (lit, dist) = FIXED.get_or_init(|| {
        let mut lit_lens = [0u8; 288];
        lit_lens[..=143].fill(8);
        lit_lens[144..=255].fill(9);
        lit_lens[256..=279].fill(7);
        lit_lens[280..=287].fill(8);
        let dist_lens = [5u8; 32];
        (
            HuffTable::from_lengths(&lit_lens).unwrap(),
            HuffTable::from_lengths(&dist_lens).unwrap(),
        )
    });
    (lit, dist)
}

fn read_dynamic_tables(br: &mut BitReader<'_>) -> Result<(HuffTable, HuffTable), String> {
    const ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let hlit = br.read_bits(5)? as usize + 257;
    let hdist = br.read_bits(5)? as usize + 1;
    let hclen = br.read_bits(4)? as usize + 4;
    if hlit > 286 || hdist > 32 {
        return Err("invalid dynamic Huffman header counts".into());
    }

    let mut cl_lens = [0u8; 19];
    for i in 0..hclen {
        cl_lens[ORDER[i]] = br.read_bits(3)? as u8;
    }
    let cl_table = HuffTable::from_lengths(&cl_lens)?;

    let total = hlit + hdist;
    let mut lens = Vec::with_capacity(total);
    while lens.len() < total {
        let sym = cl_table.decode(br)?;
        match sym {
            0..=15 => lens.push(sym as u8),
            16 => {
                let prev = *lens
                    .last()
                    .ok_or_else(|| "DEFLATE code 16 with no previous length".to_string())?;
                let rep = 3 + br.read_bits(2)? as usize;
                for _ in 0..rep {
                    lens.push(prev);
                }
            }
            17 => {
                let rep = 3 + br.read_bits(3)? as usize;
                lens.resize(lens.len() + rep, 0);
            }
            18 => {
                let rep = 11 + br.read_bits(7)? as usize;
                lens.resize(lens.len() + rep, 0);
            }
            _ => return Err("invalid code length symbol".into()),
        }
    }
    if lens.len() != total {
        return Err("dynamic Huffman lengths overshot count".into());
    }

    let lit = HuffTable::from_lengths(&lens[..hlit])?;
    let dist = HuffTable::from_lengths(&lens[hlit..])?;
    Ok((lit, dist))
}

pub fn inflate_zlib(zlib: &[u8]) -> Result<Vec<u8>, String> {
    if zlib.len() < 6 {
        return Err("zlib stream too short".into());
    }
    let cmf = zlib[0];
    let flg = zlib[1];
    if (cmf & 0x0f) != 8 {
        return Err(format!("unsupported zlib compression method {}", cmf & 0x0f));
    }
    if !(((cmf as u16) << 8) | (flg as u16)).is_multiple_of(31) {
        return Err("invalid zlib header checksum".into());
    }
    let start = if (flg & 0x20) != 0 { 6 } else { 2 };
    if start > zlib.len() {
        return Err("truncated zlib preset dictionary".into());
    }

    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];

    let mut br = BitReader::new(&zlib[start..]);
    let mut out = Vec::with_capacity(zlib.len() * 3);
    let mut owned_tables;

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        if btype == 0 {
            let (len, nlen) = br.read_aligned_u16_pair()?;
            if len != !nlen {
                return Err("corrupt stored DEFLATE block length".into());
            }
            br.copy_aligned_bytes(len as usize, &mut out)?;
        } else if btype == 1 || btype == 2 {
            let (lit_table, dist_table) = if btype == 1 {
                fixed_huff_tables()
            } else {
                owned_tables = read_dynamic_tables(&mut br)?;
                (&owned_tables.0, &owned_tables.1)
            };

            loop {
                let sym = lit_table.decode(&mut br)?;
                if sym < 256 {
                    out.push(sym as u8);
                } else if sym == 256 {
                    break;
                } else {
                    let idx = (sym - 257) as usize;
                    if idx >= 29 {
                        return Err(format!("invalid DEFLATE length symbol {sym}"));
                    }
                    let length =
                        LEN_BASE[idx] as usize + br.read_bits(LEN_EXTRA[idx])? as usize;
                    let d_sym = dist_table.decode(&mut br)? as usize;
                    if d_sym >= 30 {
                        return Err(format!("invalid DEFLATE distance symbol {d_sym}"));
                    }
                    let dist =
                        DIST_BASE[d_sym] as usize + br.read_bits(DIST_EXTRA[d_sym])? as usize;
                    if dist == 0 || dist > out.len() {
                        return Err("invalid DEFLATE back-reference distance".into());
                    }
                    let from = out.len() - dist;
                    // An overlapping copy repeats the last `dist` bytes; each round doubles them.
                    let mut left = length;
                    while left > 0 {
                        let n = left.min(out.len() - from);
                        out.extend_from_within(from..from + n);
                        left -= n;
                    }
                }
            }
        } else {
            return Err("invalid DEFLATE block type 3".into());
        }

        if bfinal != 0 {
            break;
        }
    }

    Ok(out)
}

#[inline]
fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let a = a as i32;
    let b = b as i32;
    let c = c as i32;
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

/// Call `f(y, row)` for every row, on all cores if the image is large.
fn parallel_rows(data: &mut [u8], row_len: usize, f: impl Fn(usize, &mut [u8]) + Sync) {
    if row_len == 0 {
        return;
    }
    let run = |y0: usize, rows: &mut [u8]| rows.chunks_mut(row_len).enumerate().for_each(|(i, r)| f(y0 + i, r));
    #[cfg(not(target_arch = "wasm32"))]
    if data.len() >= 4 << 20 {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let per = (data.len() / row_len).div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for (i, rows) in data.chunks_mut(per * row_len).enumerate() {
                let run = &run;
                s.spawn(move || run(i * per, rows));
            }
        });
        return;
    }
    run(0, data);
}

/// Undo a filter that depends on the pixel to the left, with the pixel size known at compile
/// time so that it stays in registers. `up` is the row above.
fn unfilter_row<const BPP: usize>(filter: u8, cur: &mut [u8], src: &[u8], up: &[u8]) {
    let (mut a, mut c) = ([0u8; BPP], [0u8; BPP]);
    let rows = cur.as_chunks_mut::<BPP>().0.iter_mut().zip(src.as_chunks::<BPP>().0).zip(up.as_chunks::<BPP>().0);
    for ((cur, src), b) in rows {
        for i in 0..BPP {
            let predicted = match filter {
                1 => a[i],
                3 => ((a[i] as u16 + b[i] as u16) >> 1) as u8,
                _ => paeth_predictor(a[i], b[i], c[i]),
            };
            a[i] = src[i].wrapping_add(predicted);
            c[i] = b[i];
        }
        cur.copy_from_slice(&a);
    }
}

fn unfilter_scanlines(
    raw: &[u8],
    width: usize,
    height: usize,
    channels: usize,
    bit_depth: u8,
) -> Result<(Vec<u8>, usize), String> {
    if width == 0 || height == 0 {
        return Ok((Vec::new(), 0));
    }
    let bpp = (channels * bit_depth as usize).div_ceil(8);
    let row_bytes = (width * channels * bit_depth as usize).div_ceil(8);
    let expected = height * (1 + row_bytes);
    if raw.len() < expected {
        return Err(format!(
            "PNG image data truncated: expected {expected} bytes, got {}",
            raw.len()
        ));
    }

    let mut out = vec![0u8; height * row_bytes];
    let above_first = vec![0u8; row_bytes];
    for y in 0..height {
        let src_row = &raw[y * (1 + row_bytes)..(y + 1) * (1 + row_bytes)];
        let (filter, src) = (src_row[0], &src_row[1..]);
        let (done, rest) = out.split_at_mut(y * row_bytes);
        let cur = &mut rest[..row_bytes];
        let up = if y > 0 { &done[(y - 1) * row_bytes..] } else { &above_first[..] };
        match filter {
            0 => cur.copy_from_slice(src),
            2 => {
                for ((c, s), u) in cur.iter_mut().zip(src).zip(up) {
                    *c = s.wrapping_add(*u);
                }
            }
            1 | 3 | 4 => match bpp {
                1 => unfilter_row::<1>(filter, cur, src, up),
                2 => unfilter_row::<2>(filter, cur, src, up),
                3 => unfilter_row::<3>(filter, cur, src, up),
                4 => unfilter_row::<4>(filter, cur, src, up),
                6 => unfilter_row::<6>(filter, cur, src, up),
                8 => unfilter_row::<8>(filter, cur, src, up),
                other => return Err(format!("unsupported PNG pixel size {other}")),
            },
            other => return Err(format!("unsupported PNG scanline filter {other}")),
        }
    }
    Ok((out, expected))
}

#[inline]
fn sample_from_row(row: &[u8], x: usize, channel: usize, n_channels: usize, bit_depth: u8) -> u8 {
    let idx = x * n_channels + channel;
    match bit_depth {
        8 => row[idx],
        16 => row[idx * 2],
        1 | 2 | 4 => {
            let bpp_bits = bit_depth as usize;
            let per_byte = 8 / bpp_bits;
            let byte = row[idx / per_byte];
            let shift = (per_byte - 1 - (idx % per_byte)) * bpp_bits;
            let mask = (1u8 << bpp_bits) - 1;
            let val = (byte >> shift) & mask;
            ((val as u16 * 255) / mask as u16) as u8
        }
        _ => 0,
    }
}

#[inline]
fn raw_index_from_row(row: &[u8], x: usize, bit_depth: u8) -> usize {
    match bit_depth {
        8 => row[x] as usize,
        1 | 2 | 4 => {
            let bpp_bits = bit_depth as usize;
            let per_byte = 8 / bpp_bits;
            let byte = row[x / per_byte];
            let shift = (per_byte - 1 - (x % per_byte)) * bpp_bits;
            let mask = (1u8 << bpp_bits) - 1;
            ((byte >> shift) & mask) as usize
        }
        _ => 0,
    }
}

#[allow(clippy::too_many_arguments)]
fn write_pass_rgba(
    pass_bytes: &[u8],
    pw: usize,
    ph: usize,
    x0: usize,
    y0: usize,
    x_step: usize,
    y_step: usize,
    full_w: usize,
    color_type: u8,
    bit_depth: u8,
    n_channels: usize,
    palette: &[[u8; 3]],
    trns: &[u8],
    rgba_out: &mut [u8],
) -> Result<(), String> {
    let row_bytes = (pw * n_channels * bit_depth as usize).div_ceil(8);
    // The usual case, a whole 8-bit image, without per-pixel branches.
    if bit_depth == 8 && x_step == 1 && y_step == 1 && matches!(color_type, 2 | 3 | 6) {
        let mut colors = [[0u8, 0, 0, 255]; 256];
        for (i, (c, rgb)) in colors.iter_mut().zip(palette).enumerate() {
            *c = [rgb[0], rgb[1], rgb[2], trns.get(i).copied().unwrap_or(255)];
        }
        if color_type == 3 && palette.len() < 256 {
            if let Some(bad) = pass_bytes.iter().find(|&&i| i as usize >= palette.len()) {
                return Err(format!("PNG palette index {bad} out of bounds ({})", palette.len()));
            }
        }
        parallel_rows(rgba_out, full_w * 4, |y, out| {
            let row = &pass_bytes[y * row_bytes..(y + 1) * row_bytes];
            let out = out.as_chunks_mut::<4>().0;
            match color_type {
                2 => out.iter_mut().zip(row.as_chunks::<3>().0).for_each(|(o, p)| *o = [p[0], p[1], p[2], 255]),
                3 => out.iter_mut().zip(row).for_each(|(o, &i)| *o = colors[i as usize]),
                _ => out.as_flattened_mut().copy_from_slice(row),
            }
        });
        return Ok(());
    }
    for py in 0..ph {
        let row = &pass_bytes[py * row_bytes..(py + 1) * row_bytes];
        let y = y0 + py * y_step;
        for px in 0..pw {
            let x = x0 + px * x_step;
            let dst = (y * full_w + x) * 4;
            let pixel = match color_type {
                0 => {
                    let g = sample_from_row(row, px, 0, 1, bit_depth);
                    [g, g, g, 255]
                }
                2 => [
                    sample_from_row(row, px, 0, 3, bit_depth),
                    sample_from_row(row, px, 1, 3, bit_depth),
                    sample_from_row(row, px, 2, 3, bit_depth),
                    255,
                ],
                3 => {
                    let idx = raw_index_from_row(row, px, bit_depth);
                    let rgb = palette.get(idx).copied().ok_or_else(|| {
                        format!("PNG palette index {idx} out of bounds ({})", palette.len())
                    })?;
                    let a = trns.get(idx).copied().unwrap_or(255);
                    [rgb[0], rgb[1], rgb[2], a]
                }
                4 => {
                    let g = sample_from_row(row, px, 0, 2, bit_depth);
                    let a = sample_from_row(row, px, 1, 2, bit_depth);
                    [g, g, g, a]
                }
                6 => [
                    sample_from_row(row, px, 0, 4, bit_depth),
                    sample_from_row(row, px, 1, 4, bit_depth),
                    sample_from_row(row, px, 2, 4, bit_depth),
                    sample_from_row(row, px, 3, 4, bit_depth),
                ],
                other => return Err(format!("unsupported PNG color type {other}")),
            };
            rgba_out[dst..dst + 4].copy_from_slice(&pixel);
        }
    }
    Ok(())
}

pub fn decode_png(bytes: &[u8]) -> Result<Texture, String> {
    if !bytes.starts_with(&PNG_SIG) {
        return Err("invalid PNG signature".into());
    }
    let mut pos = 8usize;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut interlace = 0u8;
    let mut seen_ihdr = false;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut trns: Vec<u8> = Vec::new();
    let mut idat = Vec::new();

    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let ctype = &bytes[pos + 4..pos + 8];
        pos += 8;
        if pos + len + 4 > bytes.len() {
            return Err("truncated PNG chunk".into());
        }
        let data = &bytes[pos..pos + len];
        pos += len + 4; // skip CRC

        match ctype {
            b"IHDR" => {
                if len != 13 {
                    return Err("invalid IHDR length".into());
                }
                width = u32::from_be_bytes(data[0..4].try_into().unwrap()) as usize;
                height = u32::from_be_bytes(data[4..8].try_into().unwrap()) as usize;
                bit_depth = data[8];
                color_type = data[9];
                if data[10] != 0 || data[11] != 0 {
                    return Err("unsupported PNG compression/filter method".into());
                }
                interlace = data[12];
                if interlace > 1 {
                    return Err(format!("unsupported PNG interlace method {interlace}"));
                }
                seen_ihdr = true;
            }
            b"PLTE" => {
                if !len.is_multiple_of(3) {
                    return Err("invalid PLTE chunk length".into());
                }
                palette.extend(data.as_chunks::<3>().0.iter().map(|c| [c[0], c[1], c[2]]));
            }
            b"tRNS" => {
                trns.extend_from_slice(data);
            }
            b"IDAT" => idat.extend_from_slice(data),
            b"IEND" => break,
            _ => {}
        }
    }

    if !seen_ihdr || width == 0 || height == 0 {
        return Err("missing or empty PNG IHDR".into());
    }
    let n_channels = match color_type {
        0 => 1,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        other => return Err(format!("unsupported PNG color type {other}")),
    };
    if !matches!(bit_depth, 1 | 2 | 4 | 8 | 16) {
        return Err(format!("unsupported PNG bit depth {bit_depth}"));
    }

    let raw = inflate_zlib(&idat)?;
    let mut rgba_srgb = vec![0u8; width * height * 4];

    if interlace == 0 {
        let (unfiltered, _) = unfilter_scanlines(&raw, width, height, n_channels, bit_depth)?;
        write_pass_rgba(
            &unfiltered,
            width,
            height,
            0,
            0,
            1,
            1,
            width,
            color_type,
            bit_depth,
            n_channels,
            &palette,
            &trns,
            &mut rgba_srgb,
        )?;
    } else {
        const ADAM7: [(usize, usize, usize, usize); 7] = [
            (0, 0, 8, 8),
            (4, 0, 8, 8),
            (0, 4, 4, 8),
            (2, 0, 4, 4),
            (0, 2, 2, 4),
            (1, 0, 2, 2),
            (0, 1, 1, 2),
        ];
        let mut offset = 0usize;
        for &(x0, y0, x_step, y_step) in &ADAM7 {
            if x0 >= width || y0 >= height {
                continue;
            }
            let pw = (width - x0).div_ceil(x_step);
            let ph = (height - y0).div_ceil(y_step);
            let (unfiltered, consumed) =
                unfilter_scanlines(&raw[offset..], pw, ph, n_channels, bit_depth)?;
            offset += consumed;
            write_pass_rgba(
                &unfiltered,
                pw,
                ph,
                x0,
                y0,
                x_step,
                y_step,
                width,
                color_type,
                bit_depth,
                n_channels,
                &palette,
                &trns,
                &mut rgba_srgb,
            )?;
        }
    }

    Ok(Texture {
        width,
        height,
        rgba_srgb,
    })
}

// ---------------------------------------------------------------------------
// PPM (P6 / P3) & TGA decoders
// ---------------------------------------------------------------------------

pub fn decode_ppm(bytes: &[u8]) -> Result<Texture, String> {
    let mut pos = 0usize;
    let next_token = |pos: &mut usize| -> Result<String, String> {
        loop {
            while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
                *pos += 1;
            }
            if *pos < bytes.len() && bytes[*pos] == b'#' {
                while *pos < bytes.len() && bytes[*pos] != b'\n' {
                    *pos += 1;
                }
                continue;
            }
            break;
        }
        let start = *pos;
        while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() {
            *pos += 1;
        }
        if start == *pos {
            return Err("unexpected EOF in PPM header".into());
        }
        String::from_utf8(bytes[start..*pos].to_vec())
            .map_err(|e| format!("invalid UTF-8 in PPM header: {e}"))
    };

    let magic = next_token(&mut pos)?;
    if magic != "P6" && magic != "P3" {
        return Err(format!("expected P6 or P3 PPM, got {magic}"));
    }
    let width: usize = next_token(&mut pos)?
        .parse()
        .map_err(|e| format!("invalid PPM width: {e}"))?;
    let height: usize = next_token(&mut pos)?
        .parse()
        .map_err(|e| format!("invalid PPM height: {e}"))?;
    let maxval: usize = next_token(&mut pos)?
        .parse()
        .map_err(|e| format!("invalid PPM maxval: {e}"))?;
    if maxval == 0 || maxval > 255 {
        return Err(format!("unsupported PPM maxval {maxval}"));
    }

    let mut rgba_srgb = vec![255u8; width * height * 4];
    if magic == "P6" {
        if pos >= bytes.len() || !bytes[pos].is_ascii_whitespace() {
            return Err("missing whitespace before P6 pixel data".into());
        }
        pos += 1;
        let data = &bytes[pos..];
        if data.len() < width * height * 3 {
            return Err("truncated P6 pixel data".into());
        }
        for (i, rgb) in data[..width * height * 3].as_chunks::<3>().0.iter().enumerate() {
            rgba_srgb[i * 4] = ((rgb[0] as usize * 255) / maxval) as u8;
            rgba_srgb[i * 4 + 1] = ((rgb[1] as usize * 255) / maxval) as u8;
            rgba_srgb[i * 4 + 2] = ((rgb[2] as usize * 255) / maxval) as u8;
        }
    } else {
        for i in 0..width * height {
            for c in 0..3 {
                let v: usize = next_token(&mut pos)?
                    .parse()
                    .map_err(|e| format!("invalid P3 sample: {e}"))?;
                rgba_srgb[i * 4 + c] = ((v * 255) / maxval) as u8;
            }
        }
    }
    Ok(Texture {
        width,
        height,
        rgba_srgb,
    })
}

pub fn decode_tga(bytes: &[u8]) -> Result<Texture, String> {
    if bytes.len() < 18 {
        return Err("TGA file too short".into());
    }
    let id_len = bytes[0] as usize;
    let color_map_type = bytes[1];
    let image_type = bytes[2];
    if color_map_type != 0 {
        return Err("color-mapped TGA is not supported".into());
    }
    let width = u16::from_le_bytes([bytes[12], bytes[13]]) as usize;
    let height = u16::from_le_bytes([bytes[14], bytes[15]]) as usize;
    let bpp = bytes[16];
    let desc = bytes[17];
    let top_to_bottom = (desc & 0x20) != 0;

    if width == 0 || height == 0 {
        return Err("empty TGA dimensions".into());
    }
    let channels = match bpp {
        8 => 1usize,
        24 => 3usize,
        32 => 4usize,
        _ => return Err(format!("unsupported TGA bpp {bpp}")),
    };

    let mut pos = 18 + id_len;
    if pos > bytes.len() {
        return Err("truncated TGA header".into());
    }

    let n_px = width * height;
    let mut raw = Vec::with_capacity(n_px * channels);
    match image_type {
        2 | 3 => {
            if pos + n_px * channels > bytes.len() {
                return Err("truncated uncompressed TGA pixel data".into());
            }
            raw.extend_from_slice(&bytes[pos..pos + n_px * channels]);
        }
        10 | 11 => {
            while raw.len() < n_px * channels {
                if pos >= bytes.len() {
                    return Err("truncated RLE TGA pixel data".into());
                }
                let hdr = bytes[pos];
                pos += 1;
                let count = (hdr & 0x7f) as usize + 1;
                if (hdr & 0x80) != 0 {
                    if pos + channels > bytes.len() {
                        return Err("truncated RLE TGA packet".into());
                    }
                    for _ in 0..count {
                        raw.extend_from_slice(&bytes[pos..pos + channels]);
                    }
                    pos += channels;
                } else {
                    if pos + count * channels > bytes.len() {
                        return Err("truncated raw TGA packet".into());
                    }
                    raw.extend_from_slice(&bytes[pos..pos + count * channels]);
                    pos += count * channels;
                }
            }
        }
        other => return Err(format!("unsupported TGA image type {other}")),
    }

    let mut rgba_srgb = vec![255u8; n_px * 4];
    for y in 0..height {
        let dst_y = if top_to_bottom { y } else { height - 1 - y };
        for x in 0..width {
            let s = (y * width + x) * channels;
            let d = (dst_y * width + x) * 4;
            match channels {
                1 => {
                    let g = raw[s];
                    rgba_srgb[d..d + 4].copy_from_slice(&[g, g, g, 255]);
                }
                3 => {
                    rgba_srgb[d] = raw[s + 2];
                    rgba_srgb[d + 1] = raw[s + 1];
                    rgba_srgb[d + 2] = raw[s];
                    rgba_srgb[d + 3] = 255;
                }
                4 => {
                    rgba_srgb[d] = raw[s + 2];
                    rgba_srgb[d + 1] = raw[s + 1];
                    rgba_srgb[d + 2] = raw[s];
                    rgba_srgb[d + 3] = raw[s + 3];
                }
                _ => unreachable!(),
            }
        }
    }

    Ok(Texture {
        width,
        height,
        rgba_srgb,
    })
}

/// Gamma-correct (gamma 2) and clamp a linear color to 0..255.
pub fn to_rgb(c: Color) -> [u8; 3] {
    let f = |x: f64| (x.max(0.0).sqrt().min(0.999) * 256.0) as u8;
    [f(c.x), f(c.y), f(c.z)]
}

/// ACES filmic tonemap + IEC 61966-2-1 sRGB encoding (matches display shader).
pub fn tonemap_aces_srgb(c: Color, exposure_ev: f64) -> [u8; 3] {
    let scale = exposure_ev.exp2();
    let tm = |x: f64| -> u8 {
        let v = (x * scale).max(0.0);
        let mapped = ((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14)).clamp(0.0, 1.0);
        let srgb = if mapped <= 0.003_130_8 {
            mapped * 12.92
        } else {
            1.055 * mapped.powf(1.0 / 2.4) - 0.055
        };
        (srgb.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
    };
    [tm(c.x), tm(c.y), tm(c.z)]
}

pub struct PpmImage {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
}

pub fn parse_ppm(bytes: &[u8]) -> Result<PpmImage, String> {
    let mut pos = 0;
    let next_token = |pos: &mut usize| -> Result<String, String> {
        loop {
            while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
                *pos += 1;
            }
            if *pos < bytes.len() && bytes[*pos] == b'#' {
                while *pos < bytes.len() && bytes[*pos] != b'\n' {
                    *pos += 1;
                }
                continue;
            }
            break;
        }
        let start = *pos;
        while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() {
            *pos += 1;
        }
        if start == *pos {
            return Err("unexpected EOF in PPM header".into());
        }
        String::from_utf8(bytes[start..*pos].to_vec())
            .map_err(|e| format!("invalid UTF-8 in PPM header: {e}"))
    };

    let magic = next_token(&mut pos)?;
    if magic != "P6" {
        return Err(format!("expected P6 PPM, got {magic}"));
    }
    let width: usize = next_token(&mut pos)?
        .parse()
        .map_err(|e| format!("invalid PPM width: {e}"))?;
    let height: usize = next_token(&mut pos)?
        .parse()
        .map_err(|e| format!("invalid PPM height: {e}"))?;
    let maxval: usize = next_token(&mut pos)?
        .parse()
        .map_err(|e| format!("invalid PPM maxval: {e}"))?;
    if maxval != 255 {
        return Err(format!("expected PPM maxval 255, got {maxval}"));
    }
    if pos >= bytes.len() || !bytes[pos].is_ascii_whitespace() {
        return Err("missing whitespace before PPM pixel data".into());
    }
    pos += 1;
    let expected = width * height * 3;
    let data = &bytes[pos..];
    if data.len() != expected {
        return Err(format!(
            "PPM pixel byte length mismatch: expected {expected}, got {}",
            data.len()
        ));
    }
    Ok(PpmImage {
        width,
        height,
        pixels: data.to_vec(),
    })
}

pub struct PpmDiff {
    pub rmse_norm: f64,
    pub rmse_u8: f64,
    pub mean_abs_diff: [f64; 3],
    pub max_abs_diff_u8: u8,
}

pub fn compare_ppm_bytes(a: &[u8], b: &[u8]) -> PpmDiff {
    let mut sq_sum = 0.0f64;
    let mut abs_sum = [0.0f64; 3];
    let mut max_diff = 0u8;
    let px_count = a.len() / 3;
    for i in 0..px_count {
        for c in 0..3 {
            let va = a[i * 3 + c] as f64;
            let vb = b[i * 3 + c] as f64;
            let diff = (va - vb).abs();
            sq_sum += diff * diff;
            abs_sum[c] += diff;
            max_diff = max_diff.max(diff as u8);
        }
    }
    let rmse_u8 = (sq_sum / a.len() as f64).sqrt();
    PpmDiff {
        rmse_norm: rmse_u8 / 255.0,
        rmse_u8,
        mean_abs_diff: [
            abs_sum[0] / (px_count as f64 * 255.0),
            abs_sum[1] / (px_count as f64 * 255.0),
            abs_sum[2] / (px_count as f64 * 255.0),
        ],
        max_abs_diff_u8: max_diff,
    }
}

/// Encode linear RGB pixels (top-to-bottom) as binary PFM (`PF`, little-endian `-1.0`,
/// stored bottom-to-top per the Netpbm PFM convention).
pub fn write_pfm<W: std::io::Write>(
    out: &mut W,
    w: usize,
    h: usize,
    pixels: &[Color],
) -> std::io::Result<()> {
    write!(out, "PF\n{w} {h}\n-1.0\n")?;
    for j in (0..h).rev() {
        let row = &pixels[j * w..(j + 1) * w];
        for c in row {
            out.write_all(&(c.x as f32).to_le_bytes())?;
            out.write_all(&(c.y as f32).to_le_bytes())?;
            out.write_all(&(c.z as f32).to_le_bytes())?;
        }
    }
    Ok(())
}

pub fn write_ppm_rgb_file(path: &Path, w: usize, h: usize, rgb: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
    write!(out, "P6\n{w} {h}\n255\n")?;
    out.write_all(rgb)
}

pub struct PfmImage {
    pub width: usize,
    pub height: usize,
    /// Top-to-bottom linear RGB pixels.
    pub pixels: Vec<[f32; 3]>,
}

pub fn parse_pfm(bytes: &[u8]) -> Result<PfmImage, String> {
    let mut lines = Vec::new();
    let mut pos = 0usize;
    for _ in 0..3 {
        let start = pos;
        while pos < bytes.len() && bytes[pos] != b'\n' {
            pos += 1;
        }
        if pos >= bytes.len() {
            return Err("unexpected EOF in PFM header".into());
        }
        let s = std::str::from_utf8(&bytes[start..pos])
            .map_err(|e| format!("invalid UTF-8 in PFM header: {e}"))?
            .trim();
        lines.push(s);
        pos += 1;
    }
    if lines[0] != "PF" {
        return Err(format!("expected PF PFM, got {:?}", lines[0]));
    }
    let dims: Vec<&str> = lines[1].split_whitespace().collect();
    if dims.len() != 2 {
        return Err(format!("invalid PFM dimensions line: {:?}", lines[1]));
    }
    let width: usize = dims[0].parse().map_err(|e| format!("invalid PFM width: {e}"))?;
    let height: usize = dims[1]
        .parse()
        .map_err(|e| format!("invalid PFM height: {e}"))?;
    let scale: f32 = lines[2]
        .parse()
        .map_err(|e| format!("invalid PFM scale: {e}"))?;
    if scale == 0.0 || !scale.is_finite() {
        return Err(format!("invalid PFM scale: {scale}"));
    }
    let little_endian = scale < 0.0;
    let abs_scale = scale.abs();
    let data = &bytes[pos..];
    let expected = width * height * 12;
    if data.len() != expected {
        return Err(format!(
            "PFM pixel byte length mismatch: expected {expected}, got {}",
            data.len()
        ));
    }
    let mut pixels = vec![[0.0f32; 3]; width * height];
    for j in 0..height {
        let dst_row = height - 1 - j;
        for i in 0..width {
            let off = (j * width + i) * 12;
            let mut rgb = [0.0f32; 3];
            for c in 0..3 {
                let b: [u8; 4] = data[off + c * 4..off + (c + 1) * 4].try_into().unwrap();
                let v = if little_endian {
                    f32::from_le_bytes(b)
                } else {
                    f32::from_be_bytes(b)
                };
                rgb[c] = v * abs_scale;
            }
            pixels[dst_row * width + i] = rgb;
        }
    }
    Ok(PfmImage {
        width,
        height,
        pixels,
    })
}

pub fn write_pfm_file(path: &str, w: usize, h: usize, pixels: &[Color]) -> std::io::Result<()> {
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
    write_pfm(&mut out, w, h, pixels)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xffff_ffffu32;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xedb8_8320 & mask);
            }
        }
        !crc
    }

    fn adler32(data: &[u8]) -> u32 {
        let (mut s1, mut s2) = (1u32, 0u32);
        for &b in data {
            s1 = (s1 + b as u32) % 65521;
            s2 = (s2 + s1) % 65521;
        }
        (s2 << 16) | s1
    }

    fn make_chunk(ctype: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(ctype);
        out.extend_from_slice(payload);
        let mut crc_in = Vec::with_capacity(4 + payload.len());
        crc_in.extend_from_slice(ctype);
        crc_in.extend_from_slice(payload);
        out.extend_from_slice(&crc32(&crc_in).to_be_bytes());
        out
    }

    fn make_stored_png(w: u32, h: u32, rgb: &[u8]) -> Vec<u8> {
        let mut raw = Vec::new();
        for y in 0..h as usize {
            raw.push(0); // filter None
            raw.extend_from_slice(&rgb[y * w as usize * 3..(y + 1) * w as usize * 3]);
        }
        let mut zlib = vec![0x78, 0x01, 0x01]; // zlib header + BFINAL=1, BTYPE=0
        let len = raw.len() as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(&raw);
        zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&w.to_be_bytes());
        ihdr.extend_from_slice(&h.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);

        let mut png = PNG_SIG.to_vec();
        png.extend_from_slice(&make_chunk(b"IHDR", &ihdr));
        png.extend_from_slice(&make_chunk(b"IDAT", &zlib));
        png.extend_from_slice(&make_chunk(b"IEND", &[]));
        png
    }

    #[test]
    fn texture_bilinear_sampling_and_wrapping() {
        // 2x2 texture:
        // top row (y=0, v=0.75): black (0,0,0), white (255,255,255)
        // bot row (y=1, v=0.25): red (255,0,0), green (0,255,0)
        let tex = Texture::from_rgba_srgb(
            2,
            2,
            vec![
                0, 0, 0, 255, 255, 255, 255, 255, 255, 0, 0, 255, 0, 255, 0, 255,
            ],
        );
        // Exact texel centers (OBJ v=0.75 is top row, v=0.25 is bottom row)
        assert!((tex.sample_bilinear(0.25, 0.75) - Color::new(0.0, 0.0, 0.0)).length() < 1e-12);
        assert!((tex.sample_bilinear(0.75, 0.75) - Color::new(1.0, 1.0, 1.0)).length() < 1e-12);
        assert!((tex.sample_bilinear(0.25, 0.25) - Color::new(1.0, 0.0, 0.0)).length() < 1e-12);
        assert!((tex.sample_bilinear(0.75, 0.25) - Color::new(0.0, 1.0, 0.0)).length() < 1e-12);

        // Midpoint between all 4 texels: average of (0,0,0), (1,1,1), (1,0,0), (0,1,0) = (0.5, 0.5, 0.25)
        let mid = tex.sample_bilinear(0.5, 0.5);
        assert!((mid - Color::new(0.5, 0.5, 0.25)).length() < 1e-12);

        // Wrapping across u=1.0 / v=1.0
        let wrap = tex.sample_bilinear(1.25, 1.75);
        assert!((wrap - Color::new(0.0, 0.0, 0.0)).length() < 1e-12);

        // Opacity mask application + linear bilinear alpha sampling
        let mut masked = tex.clone();
        let mask = Texture::from_rgba_srgb(
            2,
            2,
            vec![0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 255],
        );
        masked.apply_opacity_mask(&mask);
        assert!(masked.sample_alpha_bilinear(0.25, 0.75) < 1e-6);
        assert!((masked.sample_alpha_bilinear(0.75, 0.75) - 1.0).abs() < 1e-6);
        assert!((masked.sample_alpha_bilinear(0.5, 0.5) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn decode_synthetic_png_ppm_and_tga() {
        let rgb = vec![10, 20, 30, 200, 150, 100, 50, 60, 70, 255, 0, 128];
        let png = make_stored_png(2, 2, &rgb);
        let t_png = decode_png(&png).unwrap();
        assert_eq!((t_png.width, t_png.height), (2, 2));
        assert_eq!(&t_png.rgba_srgb[0..4], &[10, 20, 30, 255]);
        assert_eq!(&t_png.rgba_srgb[12..16], &[255, 0, 128, 255]);

        let mut ppm = b"P6\n2 2\n255\n".to_vec();
        ppm.extend_from_slice(&rgb);
        let t_ppm = decode_ppm(&ppm).unwrap();
        assert_eq!(t_ppm.rgba_srgb, t_png.rgba_srgb);

        // Uncompressed 24-bit top-to-bottom TGA (BGR order)
        let mut tga = vec![0u8; 18];
        tga[2] = 2; // uncompressed RGB
        tga[12] = 2;
        tga[14] = 2;
        tga[16] = 24;
        tga[17] = 0x20; // top-to-bottom
        for c in rgb.as_chunks::<3>().0 {
            tga.extend_from_slice(&[c[2], c[1], c[0]]);
        }
        let t_tga = decode_tga(&tga).unwrap();
        assert_eq!(t_tga.rgba_srgb, t_png.rgba_srgb);
    }

    #[test]
    fn decode_bundled_sponza_pngs_if_present() {
        let dir = Path::new("assets/sponza/textures");
        if !dir.exists() {
            return;
        }
        let mut count = 0;
        for entry in std::fs::read_dir(dir).unwrap() {
            let p = entry.unwrap().path();
            if p.extension().and_then(|e| e.to_str()) == Some("png") {
                let tex = Texture::load(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
                assert!(tex.width > 0 && tex.height > 0);
                assert_eq!(tex.rgba_srgb.len(), tex.width * tex.height * 4);
                count += 1;
            }
        }
        assert!(count > 0);
    }
}
