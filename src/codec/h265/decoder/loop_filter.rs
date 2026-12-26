//! The in-loop filters of a picture (8.7): deblocking, then sample adaptive
//! offset.
//!
//! The standard finishes the vertical edges of the whole picture, then the
//! horizontal ones, then the offsets. Here each step stays only as far behind
//! the one before as it must, so that the samples are still at hand:
//!
//! - A horizontal edge at row `y` needs the vertical edges done in the four
//!   rows above and below it.
//! - It changes three luma rows above it, or one chroma row. The offset of a
//!   row needs the rows next to it deblocked. So the offsets end four luma
//!   rows, or two chroma rows, above the next horizontal edge.

mod deblock;
mod sao;

use super::filter_map::{FilterMap, Sao};
use deblock::{horizontal_edges, vertical_edges};
use sao::{Offsetter, Plane};

/// Filters pictures, and keeps its working memory from one to the next.
#[derive(Default)]
pub struct LoopFilter {
    offsetters: [Offsetter; 3],
}

impl LoopFilter {
    /// Deblocks a fully reconstructed 4:2:0 picture and applies sample
    /// adaptive offset to it, in place. The result is that of the standard,
    /// which finishes each step for the whole picture before the next.
    ///
    /// `strides` are the planes' row lengths.
    pub fn filter(&mut self, planes: &mut [Vec<u8>; 3], strides: [usize; 3], map: &FilterMap) {
        if !fits(planes, strides, map) {
            debug_assert!(false, "the map is not one of this picture");
            return;
        }
        // Hardly any picture has blocks that must stay as they are, and
        // without them there is less to do.
        if map.keep.contains(&true) {
            self.filter_picture::<true>(planes, strides, map);
        } else {
            self.filter_picture::<false>(planes, strides, map);
        }
    }

    fn filter_picture<const KEEP: bool>(
        &mut self,
        planes: &mut [Vec<u8>; 3],
        strides: [usize; 3],
        map: &FilterMap,
    ) {
        let has_offsets = [0, 1, 2].map(|component| {
            map.ctbs.iter().any(|ctb| ctb.sao[component] != Sao::Off)
        });
        let side = 1 << map.log2_ctb;
        for top in (0..map.height).step_by(side) {
            let bottom = (top + side).min(map.height);
            for y in (top..bottom).step_by(16) {
                vertical_edges::<KEEP>(planes, strides, map, y);
                if y > 0 {
                    horizontal_edges::<KEEP>(planes, strides, map, y);
                }
                if y + 8 < bottom {
                    horizontal_edges::<KEEP>(planes, strides, map, y + 8);
                }
            }
            for component in 0..3 {
                if !has_offsets[component] {
                    continue;
                }
                let shift = u32::from(component != 0);
                let mut plane = Plane {
                    samples: &mut planes[component],
                    stride: strides[component],
                    width: map.width >> shift,
                    height: map.height >> shift,
                    component,
                };
                let behind = 4 >> shift;
                let (top, bottom) = (top >> shift, bottom >> shift);
                let end = if bottom == plane.height { bottom } else { bottom - behind };
                let offsetter = &mut self.offsetters[component];
                offsetter.offset_rows::<KEEP>(&mut plane, map, top.saturating_sub(behind)..top);
                offsetter.offset_rows::<KEEP>(&mut plane, map, top..end);
            }
        }
    }
}

/// Whether the map and the planes are large enough for the size of the
/// picture, and that size is one the standard allows.
fn fits(planes: &[Vec<u8>; 3], strides: [usize; 3], map: &FilterMap) -> bool {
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
        && holds(planes[0].len(), strides[0], width, height)
        && (1..3).all(|i| holds(planes[i].len(), strides[i], width / 2, height / 2))
}

/// Made-up pictures for the tests of the filters.
#[cfg(test)]
mod random {
    use super::super::filter_map::{CtbFilter, NEIGHBOURS};
    use super::super::noise::Noise;
    use super::*;

    /// The samples of three planes, and their row lengths.
    pub type Planes = ([Vec<u8>; 3], [usize; 3]);

    /// A plane that looks like a decoded picture: flat or sloping blocks of
    /// 8x8 samples with small steps between them, and some noise. The filters
    /// have all their cases there, which pure noise hardly ever gives them.
    fn blocky(noise: &mut Noise, stride: usize, height: usize) -> Vec<u8> {
        let columns = stride.div_ceil(8);
        let mut plane = vec![0; stride * height];
        let grain = noise.between(0, 3);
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
            *sample = (level + dc + slope + grain).clamp(0, 255) as u8;
        }
        plane
    }

    /// Planes for a picture of this size, one kind of samples after the other.
    pub fn planes(noise: &mut Noise, map: &FilterMap, kind: usize) -> Planes {
        let mut strides = [map.width, map.width / 2, map.width / 2];
        let planes = [0, 1, 2].map(|i| {
            strides[i] += noise.between(0, 9) as usize;
            let height = if i == 0 { map.height } else { map.height / 2 };
            match kind % 4 {
                0 => noise.samples(strides[i] * height, false),
                1 => noise.samples(strides[i] * height, true),
                _ => blocky(noise, strides[i], height),
            }
        });
        (planes, strides)
    }

    fn sao(noise: &mut Noise) -> Sao {
        let largest = [7, 7, 127][noise.between(0, 2) as usize];
        let offsets = [0; 4].map(|_: i32| noise.between(-largest - 1, largest) as i8);
        let [a, b, c, d] = offsets.map(|offset| offset.saturating_abs());
        match noise.between(0, 4) {
            0 => Sao::Off,
            1 => Sao::Band { first: noise.between(0, 31) as u8, offsets },
            _ => Sao::Edge { class: noise.between(0, 3) as u8, offsets: [a, b, -c, -d] },
        }
    }

    /// A map with anything in it, for a picture of any size. The strides are
    /// longer than they have to be.
    pub fn map(noise: &mut Noise) -> FilterMap {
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
        let (low, high) = [(0, 51), (30, 40), (45, 51), (22, 22)][noise.between(0, 3) as usize];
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
        FilterMap {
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
    use super::sao::plain::plain_sao;
    use super::*;

    /// Both filters together, each step finished for the whole picture before
    /// the next, against the fast way. One `LoopFilter` does all pictures.
    #[test]
    fn pictures_match_the_plain_filters() {
        let mut noise = Noise::new(1);
        let mut filter = LoopFilter::default();
        for round in 0..400 {
            let map = random::map(&mut noise);
            let (mut planes, strides) = random::planes(&mut noise, &map, round);
            let mut expected = planes.clone();
            plain_deblock(&mut expected, strides, &map);
            plain_sao(&mut expected, strides, &map);
            filter.filter(&mut planes, strides, &map);
            for component in 0..3 {
                let wrong = planes[component].iter().zip(&expected[component]).position(|(a, b)| a != b);
                let at = wrong.map(|i| (i % strides[component], i / strides[component]));
                let size = (map.width, map.height);
                assert_eq!(at, None, "round {round}, plane {component} of {size:?}, {}", map.log2_ctb);
            }
        }
    }

    /// Nothing in a map that the types allow may do harm.
    #[test]
    fn impossible_maps_do_no_harm() {
        let mut noise = Noise::new(2);
        for round in 0..60 {
            let mut map = random::map(&mut noise);
            let (mut planes, strides) = random::planes(&mut noise, &map, round);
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
            LoopFilter::default().filter(&mut planes, strides, &map);
        }
    }

    /// Maps that are too small are refused instead of read past their end.
    #[test]
    fn maps_of_another_size_are_refused() {
        let mut noise = Noise::new(3);
        let map = random::map(&mut noise);
        let (planes, strides) = random::planes(&mut noise, &map, 0);
        assert!(fits(&planes, strides, &map));
        let refused = |change: &dyn Fn(&mut FilterMap)| {
            let mut map = map.clone();
            change(&mut map);
            !fits(&planes, strides, &map)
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
    }
}
