//! Making the frame that a player gets out of a decoded one.

use std::time::Duration;

use super::header::{PictureHeader, PictureKind, Structure};
use super::picture::{Band, FrameLines, Layout, Reference, Source};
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

/// The part of a frame that is shown, while it is copied out row by row. Each
/// row is still at hand then, and what nothing else is predicted from needs no
/// other place.
pub struct Rows {
    planes: [Vec<u8>; 3],
    layout: Layout,
}

impl Rows {
    pub fn new(layout: &Layout) -> Self {
        let size = |plane| {
            let (width, height) = shown_size(layout, plane);
            Vec::with_capacity(width * height)
        };
        Self { planes: [0, 1, 2].map(size), layout: *layout }
    }

    /// Takes the next row of macroblocks, which is number `row` in `band`.
    pub fn take(&mut self, band: &Band, row: usize) {
        for (plane, out) in self.planes.iter_mut().enumerate() {
            let (width, height) = shown_size(&self.layout, plane);
            let stride = self.layout.stride(plane);
            let lines = self.layout.lines_per_row(plane);
            let missing = height * width - out.len();
            let from = &band.planes[plane][row * lines * stride..][..lines * stride];
            if width == stride {
                out.extend_from_slice(&from[..missing.min(from.len())]);
                continue;
            }
            for line in from.chunks_exact(stride).take(missing / width) {
                out.extend_from_slice(&line[..width]);
            }
        }
    }
}

/// The samples of a plane that are shown, with chroma as it is stored.
fn shown_size(layout: &Layout, plane: usize) -> (usize, usize) {
    match plane {
        0 => (layout.width, layout.height),
        _ if layout.has_all_chroma_lines => (layout.width.div_ceil(2), layout.height),
        _ => (layout.width.div_ceil(2), layout.height.div_ceil(2)),
    }
}

/// How a decoded frame is shown.
pub struct Showing {
    layout: Layout,
    pts: Duration,
    keeps_chroma: bool,
    scan: Scan,
    kind: PictureKind,
    repeats_field: bool,
}

impl Showing {
    /// `header` is that of the frame, or of its first field. With
    /// `keeps_chroma` chroma stays as it is stored.
    pub fn new(header: &PictureHeader, layout: Layout, pts: Duration, keeps_chroma: bool) -> Self {
        let (is_progressive, top_field_first) = match header.structure {
            Structure::Frame => (header.is_progressive, header.top_field_first),
            Structure::Field(parity) => (false, parity == 0),
        };
        let scan = match (is_progressive, top_field_first) {
            (true, _) => Scan::Progressive,
            (false, true) => Scan::TopFieldFirst,
            (false, false) => Scan::BottomFieldFirst,
        };
        let (kind, repeats_field) = (header.kind, header.repeat_first_field);
        Self { layout, pts, keeps_chroma, scan, kind, repeats_field }
    }

    /// Whether chroma loses half of its lines, so that a frame is not shown as
    /// it is stored.
    pub fn halves_chroma(&self) -> bool {
        self.layout.has_all_chroma_lines && !self.keeps_chroma
    }

    /// The frame that was copied out while it was decoded. Of its macroblocks
    /// `missing` were not there.
    pub fn rows(self, rows: Rows, missing: u32) -> Shown {
        self.planes(rows.planes, missing)
    }

    /// Copies the part of `frame` that is shown.
    pub fn frame(self, frame: &Reference, missing: u32) -> Shown {
        let lines = frame.frame();
        let planes = [0, 1, 2].map(|index| {
            let (width, height) = shown_size(&self.layout, index);
            if self.halves_chroma() && index > 0 {
                halved(&lines, index, width, height, self.scan)
            } else {
                plane(&lines, index, width, height)
            }
        });
        self.planes(planes, missing)
    }

    fn planes(self, planes: [Vec<u8>; 3], missing: u32) -> Shown {
        let Layout { width, height, .. } = self.layout;
        let chroma_width = width.div_ceil(2);
        let frame = Frame {
            pts: self.pts,
            width: width as u32,
            height: height as u32,
            planes,
            strides: [width, chroma_width, chroma_width],
            concealed_macroblocks: missing,
        };
        Shown { frame, scan: self.scan, kind: self.kind, repeats_field: self.repeats_field }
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
