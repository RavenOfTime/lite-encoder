//! Decoding one picture: the part of it that can run beside other pictures.

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::{mpsc, Arc};

use super::bits::BoolDecoder;
use super::header::{parse_compressed_header, FrameHeader, TX_MODE_SELECT};
use super::inter::Reference;
use super::loop_filter::FrameFilter;
use super::modes::{ModeMap, ModeRow};
use super::parse::{tile_rows, Coefficients, ParseInputs, TileColumn};
use super::picture::{Band, Layout};
use super::probs::{adapt_coef_probs, adapt_noncoef_probs, coef_update_factor, Counts, ProbContext};
use super::reconstruct::{Reconstruction, Sources};
use super::tables::SWITCHABLE;
use super::tiles::{Board, ColumnJob, ContextWriter, SavedContext, Tiles};
use super::window::FrameWriter;
use crate::codec::frame_threads::{BandWriter, Stop};
use crate::media::Frame;
use crate::Error;

/// Everything it takes to decode a picture. All that its headers can say is
/// worked out; what comes from other pictures may still be on its way.
pub struct PictureJob {
    /// Counts the pictures in decoding order.
    pub number: u64,
    /// The packet, and where the picture is in it.
    pub data: Arc<[u8]>,
    pub place: Range<usize>,
    pub header: Arc<FrameHeader>,
    /// The probabilities it starts from, and where its own are saved.
    pub context: SavedContext,
    pub saves_to: Option<ContextWriter>,
    /// Whether LastFrameType is KEY_FRAME.
    pub last_was_key: bool,
    /// LAST_FRAME, GOLDEN_FRAME and ALTREF_FRAME. Empty for an intra frame.
    pub references: Vec<Reference>,
    /// See `ParseInputs`.
    pub prev_modes: Option<ModeMap>,
    pub prev_segments: Option<ModeMap>,
    /// The picture's own blocks, and what publishes each tile column.
    pub modes: ModeMap,
    pub mode_writers: Vec<BandWriter<ModeRow>>,
    pub samples: BandWriter<Band>,
    /// Where pictures share their tile columns.
    pub board: Arc<Board>,
    /// Whether other pictures may be waiting for this one.
    ///
    /// With backward adaptation (8.4) the next picture's probabilities depend
    /// on everything this one counted, so it cannot start before. Then it pays
    /// to parse the whole picture before making any samples of it. Otherwise
    /// each row is reconstructed right after it is parsed, while all of it is
    /// in the processor's cache, unless that would mean to wait for another
    /// picture.
    pub others_wait: bool,
    /// Test hook: the first tile column panics.
    #[cfg(test)]
    pub column_panics: bool,
    /// Test hook: every row that can be is parsed ahead.
    #[cfg(test)]
    pub parses_ahead: bool,
}

/// The memory one picture is decoded in, kept for the next one.
#[derive(Default)]
pub struct JobMemory {
    reconstruction: Reconstruction,
    /// For each tile column its rows of superblocks. Most of them stay empty
    /// when each is used up before the next is parsed.
    coefs: Vec<Vec<Coefficients>>,
}

impl PictureJob {
    /// Decodes the picture and returns it if it is shown. Its rows are
    /// published on the way.
    pub fn run(self, memory: &mut JobMemory, stop: &Stop) -> Result<Option<Frame>, Error> {
        let header = &*self.header;
        let data = &self.data[self.place.clone()];
        // load_probs and load_probs2 (6.1.2).
        let saved = self.board.context(&self.context, self.number);
        let mut probs = saved.clone();
        let tiles_at = header.uncompressed_size + usize::from(header.header_size_in_bytes);
        let compressed = parse_compressed_header(&data[header.uncompressed_size..tiles_at], header, &mut probs)?;

        // What refresh_probs( ) (6.1.2) saves is known already unless the
        // probabilities are adapted.
        let adapts = !header.error_resilient_mode && !header.frame_parallel_decoding_mode;
        let mut saves_to = self.saves_to;
        if !adapts {
            if let Some(writer) = saves_to.take() {
                writer.publish(probs.clone());
            }
        }

        let inputs = ParseInputs {
            usable_references: std::array::from_fn(|i| {
                self.references.get(i).is_some_and(|reference| reference.scale.is_some())
            }),
            header: Arc::clone(&self.header),
            compressed,
            probs,
            prev_modes: self.prev_modes,
            prev_segments: self.prev_segments,
        };
        let tiles = Arc::new(Tiles::new(inputs, Arc::clone(&self.data), self.place.start + tiles_at..self.place.end));
        let columns = self.mode_writers.into_iter().enumerate();
        let columns = columns.map(|(index, writer)| TileColumn::new(header, index, self.modes.clone(), writer));

        let layout = Layout::new(header.width, header.height);
        let mut samples = SampleRows {
            sources: Sources { header, references: &self.references },
            modes: &self.modes,
            filter: FrameFilter::new(header),
            output: header.show_frame.then(|| FrameWriter::new(layout)),
            layout,
            writer: self.samples,
            to: &mut memory.reconstruction,
            #[cfg(test)]
            pretends_to_wait: self.parses_ahead,
        };
        samples.begin();

        let parse_first = self.others_wait && saves_to.is_some();
        // Never shorter than before: the memory is used again.
        let count = memory.coefs.len().max(1 << header.tile_cols_log2);
        memory.coefs.resize_with(count, Vec::new);
        for rows in &mut memory.coefs[..1 << header.tile_cols_log2] {
            rows.resize_with(rows.len().max(layout.rows), Coefficients::default);
        }

        if !parse_first {
            let counts = parse_and_make(&tiles, columns.collect(), &mut memory.coefs, &mut samples, stop)?;
            if let Some(writer) = saves_to {
                writer.publish(adapted_probs(&tiles.inputs, saved, self.last_was_key, &counts));
            }
            return Ok(samples.output.map(FrameWriter::into_frame));
        }

        let (sender, parsed) = mpsc::channel();
        let columns = columns.zip(&mut memory.coefs).enumerate().map(|(index, (column, coefs))| ColumnJob {
            picture: self.number,
            index,
            tiles: Arc::clone(&tiles),
            column,
            coefs: std::mem::take(coefs),
            stop: stop.clone(),
            parsed: sender.clone(),
            #[cfg(test)]
            panics: self.column_panics && index == 0,
        });
        let columns: Vec<_> = columns.collect();
        drop(sender);
        let mut counts = Vec::with_capacity(columns.len());
        // The file has the tiles one after the other. When several are damaged,
        // the error is the one of the first in that order.
        let mut first_error: Option<((usize, usize), Error)> = None;
        self.board.parse(self.number, columns.into_iter());
        for column in parsed {
            memory.coefs[column.index] = column.coefs;
            counts.push(column.counts);
            if let Err((tile_row, error)) = column.result {
                let place = (tile_row, column.index);
                if first_error.as_ref().is_none_or(|&(first, _)| place < first) {
                    first_error = Some((place, error));
                }
            }
        }
        if let Some((_, error)) = first_error {
            return Err(error);
        }
        if counts.len() < 1 << header.tile_cols_log2 {
            return Err(Error::Decode("the thread that parsed a VP9 tile column panicked".into()));
        }
        if let Some(writer) = saves_to {
            writer.publish(adapted_probs(&tiles.inputs, saved, self.last_was_key, &counts));
        }
        for sb_row in 0..layout.rows {
            stop.check()?;
            samples.predict_ahead(sb_row);
            samples.make_row(sb_row, sb_row, &memory.coefs);
        }
        Ok(samples.output.map(FrameWriter::into_frame))
    }
}

/// Parses the rows of superblocks across all tile columns, and makes the
/// samples of each as soon as it can. Returns what each column counted.
///
/// While the pictures this one refers to are not far enough, it predicts what
/// it can of the next row and parses rows ahead: then there is less to do once
/// they are, and the pictures that wait for this one get their rows earlier.
fn parse_and_make(
    tiles: &Tiles,
    columns: Vec<TileColumn>,
    coefs: &mut [Vec<Coefficients>],
    samples: &mut SampleRows,
    stop: &Stop,
) -> Result<Vec<Box<Counts>>, Error> {
    let rows = samples.layout.rows;
    let mut parser = RowParser { tiles, columns, decoders: Vec::new(), tile_row: 0, rows: 0..0 };
    // Where in `coefs` there is room for a row, and where the parsed ones are.
    // The place used last is taken first, since it is still in the processor's
    // cache.
    let mut free: Vec<usize> = (0..rows).rev().collect();
    let mut parsed = VecDeque::with_capacity(rows);
    for sb_row in 0..rows {
        let mut predicted = false;
        loop {
            stop.check()?;
            let predicts = !predicted && samples.can_predict(sb_row);
            let goes_on = || samples.would_wait(sb_row) && !predicts && parser.can_go_on(sb_row + parsed.len());
            if parsed.is_empty() || goes_on() {
                let at = free.pop().expect("a place for each row");
                parser.next_row(coefs, at)?;
                parsed.push_back(at);
            } else if !predicted {
                samples.predict_ahead(sb_row);
                predicted = true;
            } else {
                break;
            }
        }
        if let Some(at) = parsed.pop_front() {
            samples.make_row(sb_row, at, coefs);
            free.push(at);
        }
    }
    Ok(parser.columns.into_iter().map(TileColumn::finish).collect())
}

/// Parses all tile columns side by side, although the file has the tiles one
/// after the other.
struct RowParser<'a> {
    tiles: &'a Tiles,
    columns: Vec<TileColumn>,
    /// One for each tile of the current tile row.
    decoders: Vec<BoolDecoder<'a>>,
    /// The next tile row, and what is left of the current one.
    tile_row: usize,
    rows: Range<usize>,
}

impl RowParser<'_> {
    /// Whether there is a row at `sb_row` that can be parsed without waiting for
    /// the blocks of another picture.
    fn can_go_on(&self, sb_row: usize) -> bool {
        let ParseInputs { header, prev_modes, prev_segments, .. } = &self.tiles.inputs;
        let has_row = |map: &Option<ModeMap>| map.as_ref().is_none_or(|map| map.has_row(sb_row));
        sb_row < (header.mi_rows() as usize).div_ceil(8) && has_row(prev_modes) && has_row(prev_segments)
    }

    /// Parses the next row of superblocks. Its coefficients go to `at` in each
    /// entry of `coefs`.
    ///
    /// When several tiles of a tile row are damaged, the error is the one of
    /// the first in the file.
    fn next_row(&mut self, coefs: &mut [Vec<Coefficients>], at: usize) -> Result<(), Error> {
        let mut first_error = None;
        // Tile rows without superblocks are possible, but not at the end.
        while self.rows.is_empty() && first_error.is_none() {
            self.rows = tile_rows(&self.tiles.inputs.header, self.tile_row);
            self.decoders.clear();
            for column in 0..self.columns.len() {
                match self.tiles.start(self.tile_row, column) {
                    Ok(decoder) => self.decoders.push(decoder),
                    Err(error) => {
                        first_error = Some(error);
                        break;
                    }
                }
            }
            self.tile_row += 1;
        }
        for sb_row in self.rows.by_ref() {
            let mut parsed = 0;
            for ((column, decoder), coefs) in self.columns.iter_mut().zip(&mut self.decoders).zip(&mut *coefs) {
                coefs[at].clear();
                if let Err(error) = column.parse_row(&self.tiles.inputs, decoder, sb_row, &mut coefs[at]) {
                    first_error = Some(error);
                    break;
                }
                parsed += 1;
            }
            if first_error.is_none() {
                return Ok(());
            }
            // The tiles before the damaged one come first in the file, so the
            // error is theirs if they have one too.
            self.decoders.truncate(parsed);
        }
        Err(first_error.unwrap_or_else(|| Error::Decode("a VP9 picture has more rows than its tiles".into())))
    }
}

/// The probabilities that refresh_probs( ) (6.1.2) saves when they are adapted
/// to the picture. `saved` are those from before it, and `counts` what was
/// counted in each tile column.
fn adapted_probs(inputs: &ParseInputs, saved: &ProbContext, last_was_key: bool, counts: &[Box<Counts>]) -> ProbContext {
    let ParseInputs { header, compressed, probs, .. } = inputs;
    let mut sum = Counts::new();
    for counts in counts {
        sum.add(counts);
    }
    // An intra frame keeps the transform size and skip probabilities of its own
    // header.
    let mut probs = probs.clone();
    probs.load_probs(saved);
    let factor = coef_update_factor(header.frame_is_intra(), last_was_key);
    adapt_coef_probs(&mut probs.coef, &saved.coef, &sum, factor);
    if !header.frame_is_intra() {
        probs.load_probs2(saved);
        adapt_noncoef_probs(
            &mut probs,
            &sum,
            header.interpolation_filter == SWITCHABLE,
            compressed.tx_mode == TX_MODE_SELECT,
            header.allow_high_precision_mv,
        );
    }
    probs
}

/// The samples of a picture while they are made, a row of superblocks at a
/// time.
struct SampleRows<'a> {
    sources: Sources<'a>,
    modes: &'a ModeMap,
    filter: Option<FrameFilter>,
    layout: Layout,
    writer: BandWriter<Band>,
    output: Option<FrameWriter>,
    to: &'a mut Reconstruction,
    #[cfg(test)]
    pretends_to_wait: bool,
}

impl SampleRows<'_> {
    /// Whether the row at `sb_row` would have to wait for samples of another
    /// picture, as far as one can tell without its motion vectors. Blocks that
    /// hardly move need the band after the one at their own place as well, for
    /// the last lines of theirs.
    fn would_wait(&self, sb_row: usize) -> bool {
        #[cfg(test)]
        if self.pretends_to_wait {
            return true;
        }
        self.sources.references.iter().any(|reference| !reference.picture.has_band(sb_row + 1))
    }

    /// Whether the samples at the row's own place are there, so that
    /// [`Self::predict_ahead`] would not wait.
    fn can_predict(&self, sb_row: usize) -> bool {
        self.sources.references.iter().all(|reference| reference.picture.has_band(sb_row))
    }

    /// If the row at `sb_row` would have to wait, predicts those of its blocks
    /// that have no need to: most of the ones that end well above its last line.
    /// It is the next to be made, and parsed.
    fn predict_ahead(&mut self, sb_row: usize) {
        if !self.would_wait(sb_row) {
            return;
        }
        for Reference { picture, .. } in self.sources.references {
            picture.band(sb_row.min(picture.layout.rows - 1));
        }
        self.to.predict_ahead(&self.sources, self.modes.parts(sb_row));
    }

    fn begin(&mut self) {
        self.to.begin_picture(&self.layout, self.writer.spare());
    }

    /// Reconstructs, filters and publishes the next row, which is `sb_row`.
    /// `coefs` has its coefficients at `at` in each tile column.
    fn make_row(&mut self, sb_row: usize, at: usize, coefs: &[Vec<Coefficients>]) {
        for (part, coefs) in self.modes.parts(sb_row).zip(coefs) {
            self.to.add_blocks(&self.sources, part, &coefs[at]);
        }
        let window = &mut self.to.window;
        window.filter(self.filter.as_ref(), self.modes.parts(sb_row));
        if let Some(output) = &mut self.output {
            output.copy(window);
        }
        let band = if sb_row + 1 < self.layout.rows {
            window.slide(&self.layout, self.writer.spare())
        } else {
            window.take()
        };
        self.writer.publish(band);
    }
}
