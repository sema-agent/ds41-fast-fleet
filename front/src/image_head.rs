//! The size of an image from its first bytes, for images that an external encoder decodes (`external_vision.rs`). Taken from
//! the production frontend. WebP and GIF without animation are only known here: the decoder of this frontend reads neither.

use crate::vision;

/// What the external encoder takes.
const MAX_DIM: u32 = 32_768;
const MAX_PIXELS: u64 = 100_000_000;

pub fn is_webp_or_gif(media_type: &str) -> bool {
    ["image/webp", "image/gif"].iter().any(|t| media_type.trim().eq_ignore_ascii_case(t))
}

pub(crate) fn is_webp_magic(raw: &[u8]) -> bool {
    raw.len() >= 12 && &raw[0..4] == b"RIFF" && &raw[8..12] == b"WEBP"
}

pub(crate) fn is_gif_magic(raw: &[u8]) -> bool {
    raw.len() >= 10 && (&raw[0..6] == b"GIF87a" || &raw[0..6] == b"GIF89a")
}

/// Pure-Rust static single-frame GIF87a/GIF89a header parser (G3.1).
/// Extracts logical screen `(width, height)` and strictly rejects animated multi-frame GIFs.
pub(crate) fn parse_static_gif_dimensions(raw: &[u8]) -> Result<(u32, u32), String> {
    if !is_gif_magic(raw) || raw.len() < 14 {
        return Err("invalid or truncated GIF header".to_string());
    }
    let w = u32::from(u16::from_le_bytes([raw[6], raw[7]]));
    let h = u32::from(u16::from_le_bytes([raw[8], raw[9]]));
    if w == 0 || h == 0 {
        return Err("GIF image has zero dimension".to_string());
    }
    let packed = raw[10];
    let mut pos = 13usize;
    if (packed & 0x80) != 0 {
        let gct_entries = 1usize << (usize::from(packed & 0x07) + 1);
        pos = pos
            .checked_add(gct_entries * 3)
            .filter(|&p| p <= raw.len())
            .ok_or_else(|| "truncated GIF global color table".to_string())?;
    }
    let skip_sub_blocks = |buf: &[u8], p: &mut usize| -> Result<usize, String> {
        let mut total = 0usize;
        loop {
            if *p >= buf.len() {
                return Err("truncated GIF sub-block".to_string());
            }
            let sz = usize::from(buf[*p]);
            *p += 1;
            if sz == 0 {
                return Ok(total);
            }
            *p = p
                .checked_add(sz)
                .filter(|&end| end <= buf.len())
                .ok_or_else(|| "truncated GIF sub-block payload".to_string())?;
            total = total.saturating_add(sz);
        }
    };
    let mut frames = 0usize;
    let mut saw_trailer = false;
    while pos < raw.len() {
        let intro = raw[pos];
        pos += 1;
        match intro {
            0x3B => {
                saw_trailer = true;
                break; // Trailer
            }
            0x2C => {
                // M-R6-08: Validate Image Descriptor geometry (left, top, fw, fh) against logical
                // screen dimensions, LZW minimum code size (2..=8), non-empty image data, and trailer.
                if pos + 9 > raw.len() {
                    return Err("truncated GIF image descriptor".to_string());
                }
                frames += 1;
                if frames > 1 {
                    return Err("animated multi-frame GIF is not supported".to_string());
                }
                let f_left = u32::from(u16::from_le_bytes([raw[pos], raw[pos + 1]]));
                let f_top = u32::from(u16::from_le_bytes([raw[pos + 2], raw[pos + 3]]));
                let f_w = u32::from(u16::from_le_bytes([raw[pos + 4], raw[pos + 5]]));
                let f_h = u32::from(u16::from_le_bytes([raw[pos + 6], raw[pos + 7]]));
                if f_w == 0 || f_h == 0 {
                    return Err("invalid zero-sized GIF frame".to_string());
                }
                if f_left.checked_add(f_w).is_none_or(|r| r > w)
                    || f_top.checked_add(f_h).is_none_or(|b| b > h)
                {
                    return Err("GIF frame exceeds logical screen bounds".to_string());
                }
                let l_packed = raw[pos + 8];
                pos += 9;
                if (l_packed & 0x80) != 0 {
                    let lct_entries = 1usize << (usize::from(l_packed & 0x07) + 1);
                    pos = pos
                        .checked_add(lct_entries * 3)
                        .filter(|&p| p <= raw.len())
                        .ok_or_else(|| "truncated GIF local color table".to_string())?;
                }
                if pos >= raw.len() {
                    return Err("truncated GIF LZW minimum code size".to_string());
                }
                let lzw_min = raw[pos];
                if !(2..=8).contains(&lzw_min) {
                    return Err(format!("invalid GIF LZW minimum code size {lzw_min}"));
                }
                pos += 1;
                let data_bytes = skip_sub_blocks(raw, &mut pos)?;
                if data_bytes == 0 {
                    return Err("GIF frame contains empty image data".to_string());
                }
            }
            0x21 => {
                // Extension block: 1 byte label + sub-blocks
                if pos >= raw.len() {
                    return Err("truncated GIF extension label".to_string());
                }
                pos += 1;
                let _ = skip_sub_blocks(raw, &mut pos)?;
            }
            _ => return Err(format!("invalid GIF block introducer 0x{intro:02x}")),
        }
    }
    if frames == 0 {
        return Err("GIF contains no image frames".to_string());
    }
    if !saw_trailer {
        return Err("GIF missing trailer terminator".to_string());
    }
    Ok((w, h))
}

/// Pure-Rust static WebP container parser (VP8 / VP8L / non-animated VP8X).
/// Strictly rejects animated WebP (VP8X animation flag bit 1 or any ANIM/ANMF chunk).
pub fn parse_static_webp_dimensions(raw: &[u8]) -> Result<(u32, u32), String> {
    if !is_webp_magic(raw) || raw.len() < 20 {
        return Err("invalid or truncated WebP header".to_string());
    }
    let riff_size = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize;
    let riff_end = riff_size
        .checked_add(8)
        .filter(|&end| end >= 20 && end <= raw.len())
        .ok_or_else(|| "invalid WebP RIFF container size".to_string())?;

    let mut pos = 12usize;
    let mut vp8x_dims: Option<(u32, u32)> = None;
    let mut bitstream_dims: Option<(u32, u32)> = None;
    let mut bitstream_count: usize = 0;

    while pos < riff_end {
        if pos + 8 > riff_end {
            return Err("truncated WebP chunk header".to_string());
        }
        let fourcc = &raw[pos..pos + 4];
        let chunk_len = u32::from_le_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]]) as usize;
        let payload_start = pos + 8;
        let payload_end = payload_start
            .checked_add(chunk_len)
            .filter(|&e| e <= riff_end)
            .ok_or_else(|| "truncated WebP chunk payload".to_string())?;
        let p = &raw[payload_start..payload_end];

        match fourcc {
            b"ANIM" | b"ANMF" => {
                return Err("animated WebP is not supported".to_string());
            }
            b"VP8X" => {
                if vp8x_dims.is_some() || bitstream_count > 0 || p.len() < 10 {
                    return Err("invalid WebP VP8X chunk".to_string());
                }
                if (p[0] & 0x02) != 0 {
                    return Err("animated WebP is not supported".to_string());
                }
                let w = (u32::from(p[4]) | (u32::from(p[5]) << 8) | (u32::from(p[6]) << 16)) + 1;
                let h = (u32::from(p[7]) | (u32::from(p[8]) << 8) | (u32::from(p[9]) << 16)) + 1;
                vp8x_dims = Some((w, h));
            }
            b"VP8 " => {
                if p.len() < 10 || (p[0] & 0x01) != 0 || p[3..6] != [0x9D, 0x01, 0x2A] {
                    return Err("invalid WebP VP8 bitstream".to_string());
                }
                bitstream_count += 1;
                if bitstream_count > 1 {
                    return Err("WebP contains multiple image bitstreams".to_string());
                }
                let w = u32::from(u16::from_le_bytes([p[6], p[7]]) & 0x3FFF);
                let h = u32::from(u16::from_le_bytes([p[8], p[9]]) & 0x3FFF);
                bitstream_dims = Some((w, h));
            }
            b"VP8L" => {
                if p.len() < 5 || p[0] != 0x2F {
                    return Err("invalid WebP VP8L bitstream".to_string());
                }
                bitstream_count += 1;
                if bitstream_count > 1 {
                    return Err("WebP contains multiple image bitstreams".to_string());
                }
                let bits = u32::from_le_bytes([p[1], p[2], p[3], p[4]]);
                let w = (bits & 0x3FFF) + 1;
                let h = ((bits >> 14) & 0x3FFF) + 1;
                bitstream_dims = Some((w, h));
            }
            _ => {}
        }
        let padded = chunk_len.checked_add(chunk_len & 1).ok_or_else(|| "WebP chunk length overflow".to_string())?;
        pos = payload_start.checked_add(padded).ok_or_else(|| "WebP chunk offset overflow".to_string())?;
    }

    let (w, h) = bitstream_dims.ok_or_else(|| "WebP missing VP8/VP8L image bitstream".to_string())?;
    if w == 0 || h == 0 {
        return Err("WebP image has zero dimension".to_string());
    }
    if let Some((cw, ch)) = vp8x_dims {
        if (cw, ch) != (w, h) {
            return Err(format!(
                "WebP VP8X canvas {cw}x{ch} does not match bitstream {w}x{h}"
            ));
        }
    }
    Ok((w, h))
}

pub fn dimensions(raw: &[u8]) -> Result<(u32, u32), String> {
    let limit = crate::external_vision::MAX_SINGLE_RAW_BYTES;
    if raw.len() > limit {
        return Err(format!("image file of {} bytes exceeds the limit of {limit} bytes", raw.len()));
    }
    let (w, h) = if is_webp_magic(raw) {
        parse_static_webp_dimensions(raw)?
    } else if is_gif_magic(raw) {
        parse_static_gif_dimensions(raw)?
    } else {
        vision::png_or_jpeg_dimensions(raw)?
    };
    if w > MAX_DIM || h > MAX_DIM {
        return Err(format!("image dimension {w}x{h} exceeds max {MAX_DIM}"));
    }
    let pixels = u64::from(w) * u64::from(h);
    if pixels == 0 || pixels > MAX_PIXELS {
        return Err(format!("image pixel count {pixels} exceeds max {MAX_PIXELS}"));
    }
    Ok((w, h))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_webp_vp8_vp8l_vp8x_and_reject_animated() {
        // Minimal valid VP8X static WebP (100 x 200) WITH matching VP8 bitstream chunk (M10)
        let mut vp8x = Vec::new();
        vp8x.extend_from_slice(b"RIFF");
        vp8x.extend_from_slice(&40u32.to_le_bytes()); // 4("WEBP") + 18(VP8X) + 18(VP8 )
        vp8x.extend_from_slice(b"WEBP");
        vp8x.extend_from_slice(b"VP8X");
        vp8x.extend_from_slice(&10u32.to_le_bytes());
        let w_m1 = 99u32;
        let h_m1 = 199u32;
        vp8x.extend_from_slice(&[
            0x00, 0, 0, 0, // flags = 0 (static)
            (w_m1 & 0xFF) as u8, ((w_m1 >> 8) & 0xFF) as u8, ((w_m1 >> 16) & 0xFF) as u8,
            (h_m1 & 0xFF) as u8, ((h_m1 >> 8) & 0xFF) as u8, ((h_m1 >> 16) & 0xFF) as u8,
        ]);
        vp8x.extend_from_slice(b"VP8 ");
        vp8x.extend_from_slice(&10u32.to_le_bytes());
        vp8x.extend_from_slice(&[0x00, 0x00, 0x00, 0x9D, 0x01, 0x2A]);
        vp8x.extend_from_slice(&100u16.to_le_bytes());
        vp8x.extend_from_slice(&200u16.to_le_bytes());
        assert_eq!(dimensions(&vp8x).unwrap(), (100, 200));

        // M10 negative 1: VP8X-only container with NO VP8/VP8L bitstream MUST be rejected!
        let mut vp8x_only = Vec::new();
        vp8x_only.extend_from_slice(b"RIFF");
        vp8x_only.extend_from_slice(&22u32.to_le_bytes());
        vp8x_only.extend_from_slice(b"WEBP");
        vp8x_only.extend_from_slice(&vp8x[12..30]);
        assert!(dimensions(&vp8x_only).is_err());

        // M10 negative 2: VP8X canvas mismatching VP8 bitstream dimensions MUST be rejected!
        let mut vp8x_mismatch = vp8x.clone();
        vp8x_mismatch[44..46].copy_from_slice(&101u16.to_le_bytes());
        assert!(dimensions(&vp8x_mismatch).is_err());

        // Animated VP8X (flag bit 1 set) MUST be rejected!
        let mut vp8x_anim = vp8x.clone();
        vp8x_anim[20] = 0x02;
        assert!(dimensions(&vp8x_anim).is_err());

        // Minimal valid VP8L lossless WebP (320 x 240)
        let mut vp8l = Vec::new();
        vp8l.extend_from_slice(b"RIFF");
        vp8l.extend_from_slice(&18u32.to_le_bytes());
        vp8l.extend_from_slice(b"WEBP");
        vp8l.extend_from_slice(b"VP8L");
        vp8l.extend_from_slice(&5u32.to_le_bytes());
        let bits: u32 = (319u32) | (239u32 << 14);
        vp8l.push(0x2F);
        vp8l.extend_from_slice(&bits.to_le_bytes());
        vp8l.push(0x00); // even padding byte
        assert_eq!(dimensions(&vp8l).unwrap(), (320, 240));

        // Minimal valid VP8 lossy WebP (640 x 480)
        let mut vp8 = Vec::new();
        vp8.extend_from_slice(b"RIFF");
        vp8.extend_from_slice(&22u32.to_le_bytes());
        vp8.extend_from_slice(b"WEBP");
        vp8.extend_from_slice(b"VP8 ");
        vp8.extend_from_slice(&10u32.to_le_bytes());
        vp8.extend_from_slice(&[0x00, 0x00, 0x00, 0x9D, 0x01, 0x2A]);
        vp8.extend_from_slice(&640u16.to_le_bytes());
        vp8.extend_from_slice(&480u16.to_le_bytes());
        assert_eq!(dimensions(&vp8).unwrap(), (640, 480));
    }

    #[test]
    fn static_gif_and_limits() {
        // One frame of 3 x 2 with a global palette of two colours.
        let mut gif = b"GIF89a\x03\0\x02\0\x80\0\0\0\0\0\xff\xff\xff".to_vec();
        gif.extend(b"\x2c\0\0\0\0\x03\0\x02\0\0\x02\x02\x84\x51\0");
        let still = [&gif[..], b"\x3b"].concat();
        assert_eq!(dimensions(&still).unwrap(), (3, 2));
        let animated = [&gif[..], &gif[19..], b"\x3b"].concat();
        assert!(dimensions(&animated).is_err());
        assert!(dimensions(&gif[..12]).is_err());
        let mut wide = still.clone();
        wide[6..8].copy_from_slice(&40_000u16.to_le_bytes());
        assert!(dimensions(&wide).is_err());
        assert!(dimensions(&vec![0; crate::external_vision::MAX_SINGLE_RAW_BYTES + 1]).unwrap_err().contains("exceeds the limit"));
        assert!(is_webp_or_gif(" Image/WebP") && is_webp_or_gif("image/gif") && !is_webp_or_gif("image/png"));
    }
}
