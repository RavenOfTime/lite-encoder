//! The in-loop filters of a picture (8.7): deblocking, then sample adaptive
//! offset.
//!
//! The standard finishes the vertical edges of the whole picture, then the
//! horizontal ones, then the offsets. Here a row of coding tree blocks goes
//! through all of it as soon as it is decoded, and within the row each step
//! stays only as far behind the one before as it must. Which lines that leaves
//! for the next row, and why, is explained in [`super::window`].

mod deblock;
mod sao;

use super::filter_map::{FilterMap, Sao};
use super::sample::Sample;
use super::window::Window;
use deblock::{horizontal_edges, vertical_edges};
use sao::{Offsetter, Plane};

/// Filters pictures, and keeps its working memory from one to the next.
#[derive(Default)]
pub struct LoopFilter<S> {
    offsetters: [Offsetter<S>; 3],
}

impl<S: Sample> LoopFilter<S> {
    /// Deblocks a row of coding tree blocks and the edge above it, and applies
    /// sample adaptive offset to the lines that are deblocked then: all of the
    /// row but the last [`ABOVE`](super::window::ABOVE), and as many above it.
    ///
    /// The rows of a picture have to come in order, each once it and those
    /// above it are reconstructed. The result is then that of the standard,
    /// which finishes each step for the whole picture before the next.
    pub fn filter_row(&mut self, window: &mut Window<S>, map: &FilterMap, row: usize) {
        if !fits(window, map, row) {
            debug_assert!(false, "the map is not one of this picture");
            return;
        }
        // Hardly any picture has blocks that must stay as they are, and
        // without them there is less to do. The lines above are those of the
        // blocks just there.
        let top = row << map.log2_ctb;
        let bottom = (top + (1 << map.log2_ctb)).min(map.height);
        let blocks = &map.keep[(top / 8).saturating_sub(1) * map.block_stride..];
        let count = (bottom / 8 - (top / 8).saturating_sub(1)) * map.block_stride;
        if blocks[..count.min(blocks.len())].contains(&true) {
            self.filter::<true>(window, map, top, bottom);
        } else {
            self.filter::<false>(window, map, top, bottom);
        }
    }

    fn filter<const KEEP: bool>(&mut self, window: &mut Window<S>, map: &FilterMap, top: usize, bottom: usize) {
        for y in (top..bottom).step_by(16) {
            vertical_edges::<S, KEEP>(window, map, y);
            if y > 0 {
                horizontal_edges::<S, KEEP>(window, map, y);
            }
            if y + 8 < bottom {
                horizontal_edges::<S, KEEP>(window, map, y + 8);
            }
        }

        let ctb_columns = map.width.div_ceil(1 << map.log2_ctb);
        let ctbs = &map.ctbs[(top >> map.log2_ctb) * ctb_columns..][..ctb_columns];
        let ctbs_above = match top {
            0 => &[],
            _ => &map.ctbs[((top >> map.log2_ctb) - 1) * ctb_columns..][..ctb_columns],
        };
        for component in 0..map.chroma.count::<S>() {
            let (across, down) = map.chroma.shifts::<S>(component);
            let height = map.height >> down;
            let behind = map.chroma.above::<S>(component);
            let (top, bottom) = (top >> down, bottom >> down);
            let end = if bottom == height { bottom } else { bottom - behind };
            let any = [ctbs_above, ctbs]
                .map(|ctbs| ctbs.iter().any(|ctb| ctb.sao[component] != Sao::Off));
            // The lines above count for the row too, even if they have no
            // offsets themselves: the last of them is kept for it.
            for (rows, needed) in [(top.saturating_sub(behind)..top, any[0] || any[1]), (top..end, any[1])] {
                if needed {
                    let (stride, depth) = (window.strides[component], window.depths[component]);
                    let at = window.at(component, 0, rows.start);
                    let samples = &mut window.plane(component)[at..];
                    let log2_scale = if S::LONG { map.log2_sao_scale[component.min(1)] } else { 0 };
                    let width = map.width >> across;
                    let mut plane =
                        Plane { samples, depth, stride, width, height, component, across, down, log2_scale };
                    self.offsetters[component].offset_rows::<KEEP>(&mut plane, map, rows);
                }
            }
        }
    }
}

/// Whether the map is large enough for the size of the picture, the window
/// holds the row, and that size is one the standard allows.
fn fits<S: Sample>(window: &Window<S>, map: &FilterMap, row: usize) -> bool {
    let (width, height) = (map.width, map.height);
    let holds = |len: usize, stride: usize, width: usize, height: usize| {
        width <= stride && len >= stride.saturating_mul(height - 1).saturating_add(width)
    };
    let side = 1usize << map.log2_ctb.min(31);
    let ctbs = width.div_ceil(side).saturating_mul(height.div_ceil(side));
    // Sizes are multiples of the smallest coding block's, 8 or more.
    width > 0
        && height > 0
        && width % 8 == 0
        && height % 8 == 0
        && (4..=6).contains(&map.log2_ctb)
        && holds(map.vertical.len(), map.vertical_stride, width / 8, height / 4)
        && holds(map.horizontal.len(), map.horizontal_stride, width / 4, height / 8)
        && holds(map.qp_y.len(), map.block_stride, width / 8, height / 8)
        && holds(map.keep.len(), map.block_stride, width / 8, height / 8)
        && map.ctbs.len() >= ctbs
        && (S::COMMON || window.chroma == map.chroma)
        && (0..map.chroma.count::<S>())
            .all(|plane| window.strides[plane] >= width >> map.chroma.shifts::<S>(plane).0)
        && row < height.div_ceil(side)
        && window.holds(row * side..(row * side + side).min(height))
}

/// Made-up pictures for the tests of the filters.
#[cfg(test)]
mod random {
    use super::super::filter_map::{CtbFilter, NEIGHBOURS};
    use super::super::noise::Noise;
    use super::super::reference::{BandLayout, Chroma, Format};
    use super::super::sample::Depth;
    use super::*;

    /// Puts whole lines of the planes into the window, which has to hold them.
    pub fn put<S: Sample>(window: &mut Window<S>, planes: &[Vec<S>; 3], luma: std::ops::Range<usize>) {
        let (strides, chroma) = (window.strides, window.chroma);
        for (plane, to) in window.starting_at(luma.start).into_iter().enumerate().take(chroma.count::<S>()) {
            let down = chroma.shifts::<S>(plane).1;
            let lines = (luma.start >> down) * strides[plane]..(luma.end >> down) * strides[plane];
            to[..lines.len()].copy_from_slice(&planes[plane][lines]);
        }
    }

    /// The bands of a picture for `map`, each of up to `rows` rows of coding
    /// tree blocks.
    pub fn bands(map: &FilterMap, bit_depths: [u32; 2], rows: usize) -> BandLayout {
        let count = map.height.div_ceil(1 << map.log2_ctb);
        let ends: Vec<usize> = (0..count).map(|row| (row / rows * rows + rows).min(count)).collect();
        let format = Format { width: map.width, height: map.height, bit_depths, chroma: map.chroma };
        BandLayout::new(format, map.log2_ctb, &ends)
    }

    /// A window with the whole picture in it.
    pub fn whole<S: Sample>(planes: &[Vec<S>; 3], map: &FilterMap, bit_depths: [u32; 2]) -> Window<S> {
        let mut window = Window::default();
        window.begin_picture(&bands(map, bit_depths, usize::MAX / 2), None);
        put(&mut window, planes, 0..map.height);
        window
    }

    /// The samples of three planes, and their row lengths.
    pub type Planes<S> = ([Vec<S>; 3], [usize; 3]);

    /// A plane that looks like a decoded picture: flat or sloping blocks of
    /// 8x8 samples with small steps between them, and some noise. The filters
    /// have all their cases there, which pure noise hardly ever gives them.
    fn blocky<S: Sample>(noise: &mut Noise, stride: usize, height: usize, depth: Depth<S>) -> Vec<S> {
        // The numbers below are for 8 bits.
        let scale = 1 << (depth.bits() - 8);
        let columns = stride.div_ceil(8);
        let mut plane = vec![S::default(); stride * height];
        let grain = noise.between(0, 3 * scale);
        let contrast = noise.between(1, 30);
        let blocks: Vec<[i32; 3]> = (0..columns * height.div_ceil(8))
            .map(|_| [noise.between(-contrast, contrast), noise.between(-1, 1), noise.between(-1, 1)])
            .collect();
        // Now and then near one end of the range.
        let level = [128, 6, 250][noise.between(0, 2) as usize];
        for (i, sample) in plane.iter_mut().enumerate() {
            let (x, y) = (i % stride, i / stride);
            let [dc, across, down] = blocks[y / 8 * columns + x / 8];
            let slope = across * (x % 8) as i32 + down * (y % 8) as i32;
            let grain = noise.between(-grain, grain);
            *sample = depth.clip_long((level + dc + slope) * scale + grain);
        }
        plane
    }

    /// Planes for a picture of this size, one kind of samples after the other.
    pub fn planes<S: Sample>(
        noise: &mut Noise,
        map: &FilterMap,
        bit_depths: [u32; 2],
        kind: usize,
    ) -> Planes<S> {
        let strides = [0, 1, 2].map(|i| map.width >> map.chroma.shifts::<S>(i).0);
        let planes = [0, 1, 2].map(|i| {
            if i >= map.chroma.count::<S>() {
                return Vec::new();
            }
            let height = map.height >> map.chroma.shifts::<S>(i).1;
            let depth = Depth::new(bit_depths[i.min(1)]);
            match kind % 4 {
                0 => noise.samples(strides[i] * height, false, depth),
                1 => noise.samples(strides[i] * height, true, depth),
                _ => blocky(noise, strides[i], height, depth),
            }
        });
        (planes, strides)
    }

    fn sao(noise: &mut Noise) -> Sao {
        let largest = [7, 31, 127][noise.between(0, 2) as usize];
        let offsets = [0; 4].map(|_: i32| noise.between(-largest - 1, largest) as i8);
        let [a, b, c, d] = offsets.map(|offset| offset.saturating_abs());
        match noise.between(0, 4) {
            0 => Sao::Off,
            1 => Sao::Band { first: noise.between(0, 31) as u8, offsets },
            _ => Sao::Edge { class: noise.between(0, 3) as u8, offsets: [a, b, -c, -d] },
        }
    }

    /// A map with anything in it, for a picture of any size that can be kept as
    /// `S`. The strides are longer than they have to be.
    pub fn map<S: Sample>(noise: &mut Noise, bit_depths: [u32; 2]) -> FilterMap {
        let (width, height) = (8 * noise.between(1, 24) as usize, 8 * noise.between(1, 20) as usize);
        let log2_ctb = noise.between(4, 6) as u32;
        let side = 1 << log2_ctb;
        let (vertical_stride, horizontal_stride) =
            (width / 8 + noise.between(0, 3) as usize, width / 4 + noise.between(0, 3) as usize);
        let block_stride = width / 8 + noise.between(0, 3) as usize;
        // Few edges, or nearly all of them.
        let one_in = [1, 3, 12][noise.between(0, 2) as usize];
        let edges = |noise: &mut Noise, count: usize| {
            (0..count).map(|_| if noise.between(1, one_in) == 1 { noise.between(1, 2) as u8 } else { 0 }).collect()
        };
        let (mut vertical, mut horizontal): (Vec<u8>, Vec<u8>) =
            (edges(noise, vertical_stride * height / 4), edges(noise, horizontal_stride * height / 8));
        // The edges of the picture have none.
        vertical.iter_mut().step_by(vertical_stride).for_each(|bs| *bs = 0);
        horizontal[..horizontal_stride].fill(0);
        // Below 0 only for more than 8 bits.
        let (low, high) = [(-12, 51), (30, 40), (45, 51), (22, 22)][noise.between(0, 3) as usize];
        let keep = noise.between(0, 2) == 0;
        let ctb_columns = width.div_ceil(side);
        let ctb_rows = height.div_ceil(side);
        let ctbs = (0..ctb_columns * ctb_rows).map(|i| {
            let (x, y) = ((i % ctb_columns) as i32, (i / ctb_columns) as i32);
            let mut readable = if noise.between(0, 2) == 0 { noise.next() as u8 } else { 255 };
            for (bit, &(h, v)) in NEIGHBOURS.iter().enumerate() {
                let (x, y) = (x + i32::from(h), y + i32::from(v));
                if !(0..ctb_columns as i32).contains(&x) || !(0..ctb_rows as i32).contains(&y) {
                    readable &= !(1 << bit);
                }
            }
            CtbFilter {
                beta_offset: 2 * noise.between(-6, 6) as i8,
                tc_offset: 2 * noise.between(-6, 6) as i8,
                sao: [0; 3].map(|_| sao(noise)),
                readable,
            }
        });
        let ctbs = ctbs.collect();
        let chroma = if S::COMMON { Chroma::QUARTER } else { Chroma::of_type(noise.between(0, 3) as u8) };
        // The largest scales that 7.4.3.3.2 allows, or less.
        let log2_sao_scale = bit_depths.map(|bits| noise.between(0, bits.saturating_sub(10) as i32) as u32);
        FilterMap {
            chroma,
            log2_sao_scale,
            width,
            height,
            log2_ctb,
            vertical,
            vertical_stride,
            horizontal,
            horizontal_stride,
            qp_y: (0..block_stride * height / 8).map(|_| noise.between(low, high) as i8).collect(),
            keep: (0..block_stride * height / 8).map(|_| keep && noise.between(0, 3) == 0).collect(),
            block_stride,
            ctbs,
            chroma_qp_offset: [noise.between(-12, 12) as i8, noise.between(-12, 12) as i8],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::filter_map::CtbFilter;
    use super::deblock::plain::plain_deblock;
    use super::super::noise::Noise;
    use super::super::reference::Chroma;
    use super::super::sample::{Full, Wide};
    use super::sao::plain::plain_sao;
    use super::*;
    use std::ops::Range;

    /// Pictures through a window that moves on by one or more rows of coding
    /// tree blocks at a time, against both filters with each step finished for
    /// the whole picture before the next. The lines handed on have to be final
    /// when they are, and the line above the window has to be unfiltered. One
    /// `LoopFilter` and one window do all pictures.
    #[test]
    fn pictures_match_the_plain_filters() {
        pictures_match::<u8>([8, 8], 400);
        for bit_depths in [[9, 9], [10, 10], [10, 8]] {
            pictures_match::<u16>(bit_depths, 200);
        }
        for bit_depths in [[8, 8], [10, 10], [8, 9]] {
            pictures_match::<Wide>(bit_depths, 200);
        }
        for bit_depths in [[8, 12], [12, 12], [16, 16]] {
            pictures_match::<Full>(bit_depths, 200);
        }
    }

    fn pictures_match<S: Sample>(bit_depths: [u32; 2], rounds: usize) {
        let mut noise = Noise::new(1);
        let mut filter = LoopFilter::<S>::default();
        let mut window = Window::default();
        for round in 0..rounds {
            let map = random::map::<S>(&mut noise, bit_depths);
            let (planes, strides) = random::planes(&mut noise, &map, bit_depths, round);
            let (count, down) = (map.chroma.count::<S>(), |plane| map.chroma.shifts::<S>(plane).1);
            let mut expected = planes.clone();
            plain_deblock(&mut expected, strides, &map, bit_depths);
            plain_sao(&mut expected, strides, &map, bit_depths);
            let side = 1 << map.log2_ctb;
            let layout = random::bands(&map, bit_depths, noise.between(1, 3) as usize);
            let line = |row: usize| (row * side).min(map.height);
            let mut spare = None;
            let mut done = [0; 3];
            for (index, own) in layout.bands.iter().enumerate() {
                let Range { start, end } = *own;
                if index == 0 {
                    window.begin_picture(&layout, spare.take());
                } else {
                    spare = Some(window.slide(&layout, index, spare.take()));
                    for plane in 0..count {
                        let y = (start >> down(plane)) - 1;
                        let above = &planes[plane][y * strides[plane]..][..strides[plane]];
                        assert_eq!(window.lines(plane, y..y + 1), above, "round {round}, plane {plane}, line {y}");
                    }
                }
                random::put(&mut window, &planes, start..end);
                window.keep_unfiltered();
                window.restore_filtered();
                for row in start / side..end.div_ceil(side) {
                    filter.filter_row(&mut window, &map, row);
                    for plane in 0..count {
                        let bottom = line(row + 1) >> down(plane);
                        let above = map.chroma.above::<S>(plane);
                        let final_end = if line(row + 1) == map.height { bottom } else { bottom - above };
                        let lines = std::mem::replace(&mut done[plane], final_end)..final_end;
                        let stride = strides[plane];
                        let expected = &expected[plane][lines.start * stride..lines.end * stride];
                        let wrong = window.lines(plane, lines.clone()).iter().zip(expected).position(|(a, b)| a != b);
                        let at = wrong.map(|i| (i % stride, i / stride + lines.start));
                        let size = (map.width, map.height);
                        assert_eq!(at, None, "round {round}, plane {plane} of {size:?}, {side}, {own:?}, {bit_depths:?}");
                    }
                }
            }
            assert_eq!(done, [0, 1, 2].map(|plane| if plane < count { map.height >> down(plane) } else { 0 }));
        }
    }

    /// Nothing in a map that the types allow may do harm.
    #[test]
    fn impossible_maps_do_no_harm() {
        try_impossible_maps::<u8>([8, 8]);
        try_impossible_maps::<u16>([10, 10]);
        try_impossible_maps::<Wide>([10, 10]);
        try_impossible_maps::<Full>([16, 16]);
    }

    fn try_impossible_maps<S: Sample>(bit_depths: [u32; 2]) {
        let mut noise = Noise::new(2);
        for round in 0..60 {
            let mut map = random::map::<S>(&mut noise, bit_depths);
            let (planes, _) = random::planes::<S>(&mut noise, &map, bit_depths, round);
            // Edges at the picture's own edges cannot be filtered.
            map.vertical.iter_mut().for_each(|bs| *bs = noise.next() as u8);
            map.horizontal.iter_mut().for_each(|bs| *bs = noise.next() as u8);
            map.qp_y.iter_mut().for_each(|qp| *qp = noise.next() as i8);
            map.chroma_qp_offset = [noise.next() as i8, noise.next() as i8];
            let offsets = |noise: &mut Noise| [0; 4].map(|_: u8| noise.next() as i8);
            for ctb in &mut map.ctbs {
                *ctb = CtbFilter {
                    beta_offset: noise.next() as i8,
                    tc_offset: noise.next() as i8,
                    sao: [
                        Sao::Edge { class: noise.next() as u8, offsets: offsets(&mut noise) },
                        Sao::Band { first: noise.next() as u8, offsets: offsets(&mut noise) },
                        Sao::Edge { class: 2, offsets: [i8::MIN; 4] },
                    ],
                    readable: 255,
                };
            }
            let mut window = random::whole(&planes, &map, bit_depths);
            let mut filter = LoopFilter::default();
            for row in 0..map.height.div_ceil(1 << map.log2_ctb) {
                filter.filter_row(&mut window, &map, row);
            }
        }
    }

    /// Maps that are too small are refused instead of read past their end.
    #[test]
    fn maps_of_another_size_are_refused() {
        let mut noise = Noise::new(3);
        let map = random::map::<u8>(&mut noise, [8, 8]);
        let (planes, _) = random::planes::<u8>(&mut noise, &map, [8, 8], 0);
        let window = random::whole(&planes, &map, [8, 8]);
        let last = (map.height - 1) >> map.log2_ctb;
        assert!((0..=last).all(|row| fits(&window, &map, row)));
        assert!(!fits(&window, &map, last + 1));
        let refused = |change: &dyn Fn(&mut FilterMap)| {
            let mut map = map.clone();
            change(&mut map);
            !fits(&window, &map, last)
        };
        assert!(refused(&|map| map.width += 8 * 40));
        assert!(refused(&|map| map.height += 8));
        assert!(refused(&|map| map.width = 0));
        assert!(refused(&|map| (map.width, map.height) = (usize::MAX - 7, usize::MAX - 7)));
        assert!(refused(&|map| map.block_stride = usize::MAX));
        assert!(refused(&|map| map.width -= 1));
        assert!(refused(&|map| map.log2_ctb = 3));
        assert!(refused(&|map| map.log2_ctb = 99));
        assert!(refused(&|map| map.vertical.clear()));
        assert!(refused(&|map| map.horizontal.clear()));
        assert!(refused(&|map| map.qp_y.clear()));
        assert!(refused(&|map| map.keep.clear()));
        assert!(refused(&|map| map.ctbs.clear()));

        // Planes of another shape.
        let map = random::map::<Wide>(&mut noise, [8, 8]);
        let (planes, _) = random::planes::<Wide>(&mut noise, &map, [8, 8], 0);
        let window = random::whole(&planes, &map, [8, 8]);
        assert!(fits(&window, &map, 0));
        for chroma in [0, 1, 2, 3].map(Chroma::of_type) {
            assert_eq!(fits(&window, &FilterMap { chroma, ..map.clone() }, 0), chroma == map.chroma);
        }
    }
}
