//! Making the frame that a player gets out of a decoded one.

use std::time::Duration;

use super::header::PictureKind;
use super::picture::{FrameLines, Layout, Reference, Source};
use crate::codec::h264::scan::Scan;
use crate::media::Frame;

/// A decoded frame and how it is meant to be shown.
#[derive(Debug, Clone)]
pub struct Shown {
    /// 4:2:0, unless [`Frontend::keep_chroma`](super::decoder::Frontend::keep_chroma)
    /// was asked for.
    pub frame: Frame,
    pub scan: Scan,
    /// What the frame, or its first field, was predicted from.
    pub kind: PictureKind,
    /// Whether the field that comes first is shown a second time, after the
    /// other. Films at 24 frames a second fill 60 fields like that.
    pub repeats_field: bool,
}

/// Copies the part of `frame` that is shown. With `keeps_chroma` chroma stays
/// as it is stored.
pub fn copy_out(
    frame: &Reference,
    layout: &Layout,
    scan: Scan,
    pts: Duration,
    missing: u32,
    keeps_chroma: bool,
) -> Frame {
    let lines = frame.frame();
    let (width, height) = (layout.width, layout.height);
    let (chroma_width, chroma_height) = (width.div_ceil(2), height.div_ceil(2));
    let luma = plane(&lines, 0, width, height);
    let halves = layout.has_all_chroma_lines && !keeps_chroma;
    let chroma = |index| {
        if halves {
            halved(&lines, index, chroma_width, height, scan)
        } else {
            let rows = if layout.has_all_chroma_lines { height } else { chroma_height };
            plane(&lines, index, chroma_width, rows)
        }
    };
    Frame {
        pts,
        width: width as u32,
        height: height as u32,
        planes: [luma, chroma(1), chroma(2)],
        strides: [width, chroma_width, chroma_width],
        concealed_macroblocks: missing,
    }
}

fn plane(lines: &FrameLines, plane: usize, width: usize, height: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(width * height);
    for line in 0..height {
        out.extend_from_slice(&lines.line(plane, line)[..width]);
    }
    out
}

/// A chroma plane of a 4:2:2 picture with half its `height`.
///
/// Two lines of the same moment make one. In an interlaced frame those are not
/// neighbours, and the samples of 4:2:0 do not lie in the middle between them:
/// in the first field a quarter of the way, in the second three quarters
/// (H.262, figures 6-2 and 6-3).
fn halved(lines: &FrameLines, plane: usize, width: usize, height: usize, scan: Scan) -> Vec<u8> {
    let rows = height.div_ceil(2);
    let mut out = Vec::with_capacity(width * rows);
    for row in 0..rows {
        let (first, step, weights) = match (scan, row % 2) {
            (Scan::Progressive, _) => (2 * row, 1, [2, 2]),
            (_, 0) => (2 * row, 2, [3, 1]),
            _ => (2 * row - 1, 2, [1, 3]),
        };
        // The last lines of a height that is no multiple of 4.
        let first = first.min(height - 1);
        let second = if first + step < height { first + step } else { first };
        let (a, b) = (&lines.line(plane, first)[..width], &lines.line(plane, second)[..width]);
        out.extend(a.iter().zip(b).map(|(&a, &b)| {
            ((u16::from(a) * weights[0] + u16::from(b) * weights[1] + 2) >> 2) as u8
        }));
    }
    out
}
