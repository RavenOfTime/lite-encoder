//! Palette blocks: their colours (5.11.46), the index of each sample
//! (5.11.49, 5.11.50) and the prediction (7.11.4).

use super::picture::Stored;
use super::reconstruct::Reconstructor;
use super::records::Palette;
use super::tables::*;
use super::tile::{Block, TileDecoder, SB};

/// Samples in a row of a colour map.
const MAP_STRIDE: usize = 64;

/// `Palette_Color_Context` (9.3), by `ColorContextHash`. Other hashes do
/// not occur.
const PALETTE_COLOR_CONTEXT: [u8; 9] = [0, 0, 0, 0, 0, 4, 3, 2, 1];

impl TileDecoder<'_> {
    /// `palette_mode_info()` (5.11.46).
    pub fn palette_mode_info(&mut self, b: &mut Block) {
        let size_ctx = b.w4.ilog2() as usize + b.h4.ilog2() as usize - 2;
        if b.y_mode == DC_PRED {
            let ctx =
                self.neighbours(b).iter().flatten().filter(|n| n.palette_sizes[0] > 0).count();
            if self.symbols.flag(&mut self.cdfs.palette_y_mode[size_ctx][ctx]) {
                let size = 2 + self.symbols.symbol(&mut self.cdfs.palette_y_size[size_ctx]);
                b.palette_sizes[0] = size;
                self.read_rising_colors(b, 0, size);
            }
        }
        if b.has_chroma && b.uv_mode == DC_PRED {
            let ctx = usize::from(b.palette_sizes[0] > 0);
            if self.symbols.flag(&mut self.cdfs.palette_uv_mode[ctx]) {
                let size = 2 + self.symbols.symbol(&mut self.cdfs.palette_uv_size[size_ctx]);
                b.palette_sizes[1] = size;
                self.read_rising_colors(b, 1, size);
                self.read_v_colors(size);
            }
        }
    }

    /// `palette_colors_y` or `palette_colors_u`: some come from the
    /// neighbours' palettes, the others are coded as steps upwards.
    fn read_rising_colors(&mut self, b: &Block, plane: usize, size: usize) {
        let bit_depth = u32::from(self.seq.bit_depth);
        let (cache, cached) = self.palette_cache(b, plane);
        let mut colors = [0u16; 8];
        let mut n = 0;
        for &color in &cache[..cached] {
            if n == size {
                break;
            }
            if self.symbols.bit() == 1 {
                colors[n] = color;
                n += 1;
            }
        }
        if n < size {
            colors[n] = self.symbols.literal(bit_depth) as u16;
            n += 1;
        }
        if n < size {
            // Two luma colours can't be equal, two U colours can.
            let least = 1 - plane as u32;
            let most = (1 << bit_depth) - 1;
            let mut bits = bit_depth - 3 + self.symbols.literal(2);
            while n < size {
                let delta = self.symbols.literal(bits) + least;
                let color = (u32::from(colors[n - 1]) + delta).min(most);
                colors[n] = color as u16;
                bits = bits.min(ceil_log2(most + 1 - color - least));
                n += 1;
            }
        }
        colors[..size].sort_unstable();
        self.work.palette[plane] = colors;
    }

    /// `palette_colors_v`.
    fn read_v_colors(&mut self, size: usize) {
        let bit_depth = u32::from(self.seq.bit_depth);
        let mut colors = [0u16; 8];
        if self.symbols.bit() == 1 {
            let range = 1 << bit_depth;
            let bits = bit_depth - 4 + self.symbols.literal(2);
            let mut value = self.symbols.literal(bit_depth) as i32;
            colors[0] = value as u16;
            for color in &mut colors[1..size] {
                let mut delta = self.symbols.literal(bits) as i32;
                if delta != 0 && self.symbols.bit() == 1 {
                    delta = -delta;
                }
                value += delta;
                if value < 0 {
                    value += range;
                }
                if value >= range {
                    value -= range;
                }
                value = value.clamp(0, range - 1);
                *color = value as u16;
            }
        } else {
            for color in &mut colors[..size] {
                *color = self.symbols.literal(bit_depth) as u16;
            }
        }
        self.work.palette[2] = colors;
    }

    /// `get_palette_cache()` (5.11.46). Rows of 64 samples don't look at
    /// what is above them.
    fn palette_cache(&self, b: &Block, plane: usize) -> ([u16; 16], usize) {
        let [above, left] = self.neighbours(b);
        let size = |n: Option<&super::frame::BlockInfo>| {
            n.map_or(0, |n| usize::from(n.palette_sizes[plane]))
        };
        let above = if b.row.is_multiple_of(16) { 0 } else { size(above) };
        merge_palettes(
            &self.work.above_palette[plane][b.col][..above],
            &self.work.left_palette[plane][b.row % SB][..size(left)],
        )
    }

    /// Keeps the block's palettes for the blocks below and to the right.
    pub fn store_palettes(&mut self, b: &Block) {
        for plane in 0..2 {
            if b.palette_sizes[plane] == 0 {
                continue;
            }
            let palette = self.work.palette[plane];
            self.work.above_palette[plane][b.col..b.col + b.w4].fill(palette);
            let row = b.row % SB;
            self.work.left_palette[plane][row..row + b.h4].fill(palette);
        }
    }

    /// `palette_tokens()` (5.11.49).
    pub fn palette_tokens(&mut self, b: &mut Block) {
        if b.palette_sizes == [0; 2] {
            return;
        }
        let mut palette = Palette { colors: self.work.palette, maps: [(0, 0); 2] };
        let (mut width, mut height) = (b.w4 * 4, b.h4 * 4);
        let mut on_screen_width = width.min((self.frame.mi_cols - b.col) * 4);
        let mut on_screen_height = height.min((self.frame.mi_rows - b.row) * 4);
        if b.palette_sizes[0] > 0 {
            let size = (width, height);
            palette.maps[0] =
                self.read_color_map(0, b.palette_sizes[0], size, (on_screen_width, on_screen_height));
        }
        if b.palette_sizes[1] > 0 {
            let (sx, sy) = (self.frame.sub_x, self.frame.sub_y);
            width >>= sx;
            height >>= sy;
            on_screen_width >>= sx;
            on_screen_height >>= sy;
            if width < 4 {
                width += 2;
                on_screen_width += 2;
            }
            if height < 4 {
                height += 2;
                on_screen_height += 2;
            }
            let size = (width, height);
            palette.maps[1] =
                self.read_color_map(1, b.palette_sizes[1], size, (on_screen_width, on_screen_height));
        }
        b.palette = self.records.palettes.len() as u32;
        self.records.palettes.push(palette);
    }

    /// One colour map, diagonal by diagonal, each from its top right end.
    /// Gives where it is in the records and the length of its rows.
    fn read_color_map(
        &mut self,
        plane: usize,
        colors: usize,
        (width, height): (usize, usize),
        (on_screen_width, on_screen_height): (usize, usize),
    ) -> (usize, usize) {
        let first = self.non_symmetric(colors as u32) as u8;
        let map = &mut *self.work.color_map;
        map[0] = first;
        for i in 1..on_screen_height + on_screen_width - 1 {
            let from = (i + 1).saturating_sub(on_screen_height);
            for x in (from..=i.min(on_screen_width - 1)).rev() {
                let y = i - x;
                let at = y * MAP_STRIDE + x;
                let left = (x > 0).then(|| map[at - 1]);
                let above = (y > 0).then(|| map[at - MAP_STRIDE]);
                let corner = (x > 0 && y > 0).then(|| map[at - MAP_STRIDE - 1]);
                let order = ColorOrder::new(left, corner, above);
                let ctx = usize::from(PALETTE_COLOR_CONTEXT[order.hash]);
                let cdfs = &mut *self.cdfs;
                let index = match colors {
                    2 => self.symbols.symbol(&mut cdfs.palette_size_2_color[plane][ctx]),
                    3 => self.symbols.symbol(&mut cdfs.palette_size_3_color[plane][ctx]),
                    4 => self.symbols.symbol(&mut cdfs.palette_size_4_color[plane][ctx]),
                    5 => self.symbols.symbol(&mut cdfs.palette_size_5_color[plane][ctx]),
                    6 => self.symbols.symbol(&mut cdfs.palette_size_6_color[plane][ctx]),
                    7 => self.symbols.symbol(&mut cdfs.palette_size_7_color[plane][ctx]),
                    _ => self.symbols.symbol(&mut cdfs.palette_size_8_color[plane][ctx]),
                };
                map[at] = order.color(index as u8);
            }
        }
        // What lies outside the picture repeats its edge.
        for row in map.as_chunks_mut::<MAP_STRIDE>().0.iter_mut().take(on_screen_height) {
            let last = row[on_screen_width - 1];
            row[on_screen_width..width].fill(last);
        }
        for y in on_screen_height..height {
            let last = (on_screen_height - 1) * MAP_STRIDE;
            map.copy_within(last..last + width, y * MAP_STRIDE);
        }
        let maps = &mut self.records.color_maps;
        let start = maps.len();
        for row in map.as_chunks::<MAP_STRIDE>().0.iter().take(height) {
            maps.extend_from_slice(&row[..width]);
        }
        (start, width)
    }
}

impl<S: Stored> Reconstructor<'_, S> {
    /// The palette prediction process (7.11.4) for a transform block at
    /// (`start_x`, `start_y`), which is (`x4`, `y4`) into the block.
    pub fn predict_palette(
        &mut self,
        palette: &Palette,
        plane: usize,
        (start_x, start_y): (usize, usize),
        (x4, y4): (usize, usize),
        tx: usize,
    ) {
        let (w, h) = (1 << TX_WIDTH_LOG2[tx], 1 << TX_HEIGHT_LOG2[tx]);
        let colors = &palette.colors[plane];
        let (start, stride) = palette.maps[plane.min(1)];
        let map = &self.records.color_maps[start..];
        for y in 0..h {
            let from = (y4 * 4 + y) * stride + x4 * 4;
            let row = &mut self.window.planes[plane].row_mut(start_y + y)[start_x..start_x + w];
            for (sample, &index) in row.iter_mut().zip(&map[from..from + w]) {
                *sample = S::from_u16(colors[usize::from(index & 7)]);
            }
        }
    }
}

/// `CeilLog2()` (4.7).
fn ceil_log2(x: u32) -> u32 {
    if x < 2 {
        0
    } else {
        (x - 1).ilog2() + 1
    }
}

/// The merge in `get_palette_cache()`: both lists rise already, and the
/// result has each colour once.
fn merge_palettes(above: &[u16], left: &[u16]) -> ([u16; 16], usize) {
    let mut out = [0; 16];
    let mut n = 0;
    let (mut a, mut l) = (above.iter().peekable(), left.iter().peekable());
    loop {
        let color = match (a.peek(), l.peek()) {
            (Some(&&x), Some(&&y)) if y < x => {
                l.next();
                y
            }
            (Some(&&x), _) => {
                a.next();
                x
            }
            (None, Some(&&y)) => {
                l.next();
                y
            }
            (None, None) => return (out, n),
        };
        if n == 0 || out[n - 1] != color {
            out[n] = color;
            n += 1;
        }
    }
}

/// `get_palette_color_context()` (5.11.50): the colours of the neighbours
/// come first, the most frequent before the others, and then the rest in
/// their own order.
struct ColorOrder {
    /// The neighbours' colours.
    first: [u8; 3],
    count: usize,
    /// `ColorContextHash`.
    hash: usize,
}

impl ColorOrder {
    fn new(left: Option<u8>, corner: Option<u8>, above: Option<u8>) -> ColorOrder {
        // Colour and score.
        let mut list = [(0u8, 0usize); 3];
        let mut count = 0;
        for (color, score) in [(left, 2), (corner, 1), (above, 2)] {
            let Some(color) = color else { continue };
            match list[..count].iter_mut().find(|entry| entry.0 == color) {
                Some(entry) => entry.1 += score,
                None => {
                    list[count] = (color, score);
                    count += 1;
                }
            }
        }
        list[..count].sort_unstable_by_key(|&(color, score)| (std::cmp::Reverse(score), color));
        // Palette_Color_Hash_Multipliers (9.3).
        let hash = list[0].1 + 2 * list[1].1 + 2 * list[2].1;
        ColorOrder { first: list.map(|entry| entry.0), count, hash }
    }

    /// `ColorOrder[ index ]`.
    fn color(&self, index: u8) -> u8 {
        let first = &self.first[..self.count];
        if let Some(&color) = first.get(usize::from(index)) {
            return color;
        }
        // Counts up over the colours that are not in the list.
        let mut color = index - self.count as u8;
        let mut skipped = self.first;
        skipped[..self.count].sort_unstable();
        for &taken in &skipped[..self.count] {
            color += u8::from(taken <= color);
        }
        color
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cache_merges_both_neighbours_without_repeats() {
        let merge = |a: &[u16], l: &[u16]| {
            let (colors, n) = merge_palettes(a, l);
            colors[..n].to_vec()
        };
        assert_eq!(merge(&[10, 20, 30], &[5, 20, 40]), [5, 10, 20, 30, 40]);
        assert_eq!(merge(&[], &[1, 1, 2]), [1, 2]);
        assert_eq!(merge(&[3, 3, 9], &[]), [3, 9]);
        assert_eq!(merge(&[7], &[7]), [7]);
        assert_eq!(merge(&[], &[]), []);
        let (odd, even) = ([1, 3, 5, 7, 9, 11, 13, 15], [2, 4, 6, 8, 10, 12, 14, 16]);
        assert_eq!(merge(&odd, &even), (1..=16).collect::<Vec<u16>>());
    }

    /// The function as section 5.11.50 prints it.
    fn direct(
        left: Option<u8>,
        corner: Option<u8>,
        above: Option<u8>,
        n: usize,
    ) -> ([u8; 8], usize) {
        let mut scores = [0; 8];
        let mut order: [u8; 8] = std::array::from_fn(|i| i as u8);
        for (neighbour, score) in [(left, 2), (corner, 1), (above, 2)] {
            if let Some(color) = neighbour {
                scores[usize::from(color)] += score;
            }
        }
        for i in 0..3 {
            let mut max = i;
            for j in i + 1..n {
                if scores[j] > scores[max] {
                    max = j;
                }
            }
            scores[i..=max].rotate_right(1);
            order[i..=max].rotate_right(1);
        }
        (order, scores[0] + 2 * scores[1] + 2 * scores[2])
    }

    #[test]
    fn color_order_matches_the_printed_function() {
        for n in 2..=8usize {
            let colors = || std::iter::once(None).chain((0..n as u8).map(Some));
            for left in colors() {
                for above in colors() {
                    for corner in colors() {
                        if corner.is_some() != (left.is_some() && above.is_some())
                            || left.is_none() && above.is_none()
                        {
                            continue;
                        }
                        let ours = ColorOrder::new(left, corner, above);
                        let (order, hash) = direct(left, corner, above, n);
                        assert_eq!(ours.hash, hash);
                        let colors: Vec<u8> = (0..n).map(|i| ours.color(i as u8)).collect();
                        assert_eq!(colors, order[..n], "{left:?} {corner:?} {above:?}");
                    }
                }
            }
        }
    }
}
