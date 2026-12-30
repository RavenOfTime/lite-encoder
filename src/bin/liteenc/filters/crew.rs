//! Filters that treat every picture alone, at work on several of them at the
//! same time.
//!
//! The pictures come out in the order in which they came in, and always after
//! the same number of others, so that an output does not depend on how fast the
//! threads are.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use lite_encoder::Error;

use super::more::Moment;
use super::stage::{Layer, Shot, Stage};
use crate::run::Failure;

/// More threads than this only wait for memory.
const MOST_THREADS: usize = 16;

/// How many bytes the pictures may take that all filters of an output have in
/// work, about.
const MOST_IN_WORK: u64 = 384 << 20;

/// What is done to a picture. It may keep things that save time, but nothing
/// from one picture that changes what becomes of another.
pub trait Work: Send {
    fn run(&mut self, layer: &mut Layer, moment: Moment) -> Result<(), Error>;

    /// The same once more, for another thread.
    fn another(&self) -> Box<dyn Work>;
}

impl<F> Work for F
where
    F: FnMut(&mut Layer, Moment) -> Result<(), Error> + Clone + Send + 'static,
{
    fn run(&mut self, layer: &mut Layer, moment: Moment) -> Result<(), Error> {
        self(layer, moment)
    }

    fn another(&self) -> Box<dyn Work> {
        Box::new(self.clone())
    }
}

type Job = Box<dyn FnOnce() + Send>;

/// The threads that the filters of an output share. They start with the first
/// picture for them, and end when nobody can give them another one.
#[derive(Clone)]
pub struct Hands(Arc<Shared>);

struct Shared {
    threads: usize,
    /// How many filters give them pictures.
    crews: AtomicU64,
    jobs: OnceLock<Sender<Job>>,
}

impl Hands {
    /// 0 is for all cores. With one thread everything is done right where it is
    /// asked for.
    pub fn new(threads: usize) -> Self {
        let threads = match threads {
            0 => std::thread::available_parallelism().map_or(1, usize::from),
            threads => threads,
        };
        let threads = threads.min(MOST_THREADS);
        Hands(Arc::new(Shared { threads, crews: AtomicU64::new(0), jobs: OnceLock::new() }))
    }

    /// Let the stages that can use them know about these threads.
    pub fn lend<T>(&self, stages: &mut [Box<dyn Stage<T>>]) {
        stages.iter_mut().for_each(|stage| stage.use_hands(self));
    }

    fn give(&self, job: Job) {
        let jobs = self.0.jobs.get_or_init(|| {
            let (sender, receiver) = channel::<Job>();
            let receiver = Arc::new(Mutex::new(receiver));
            for _ in 0..self.0.threads {
                let receiver = Arc::clone(&receiver);
                std::thread::spawn(move || loop {
                    let next = receiver.lock().unwrap_or_else(PoisonError::into_inner).recv();
                    match next {
                        Ok(job) => job(),
                        Err(_) => return,
                    }
                });
            }
            sender
        });
        // Whoever waits for the job sees it if there is no thread left.
        let _ = jobs.send(job);
    }
}

/// Jobs whose results come back in the order in which they were given.
pub struct Row<T> {
    hands: Hands,
    waiting: VecDeque<Receiver<T>>,
}

impl<T: Send + 'static> Row<T> {
    /// 0 is for all cores.
    pub fn new(threads: usize) -> Self {
        Row { hands: Hands::new(threads), waiting: VecDeque::new() }
    }

    /// Have something done, and take the oldest result if enough is in work.
    /// `bytes` is about how much memory the job holds on to.
    pub fn push(
        &mut self,
        bytes: u64,
        job: impl FnOnce() -> T + Send + 'static,
    ) -> Result<Option<T>, Error> {
        let threads = self.hands.0.threads;
        if threads == 1 {
            return Ok(Some(job()));
        }
        let (sender, receiver) = channel();
        self.hands.give(Box::new(move || {
            // Nobody waits for it any more after a failure.
            let _ = sender.send(job());
        }));
        self.waiting.push_back(receiver);
        let most = usize::try_from(MOST_IN_WORK / bytes.max(1)).unwrap_or(usize::MAX);
        if self.waiting.len() > threads.min(most) { self.next() } else { Ok(None) }
    }

    /// The oldest result, as soon as it is there.
    pub fn next(&mut self) -> Result<Option<T>, Error> {
        let Some(first) = self.waiting.pop_front() else {
            return Ok(None);
        };
        first.recv().map(Some).map_err(|_| Error::Encode("a picture could not be encoded".into()))
    }
}

type Done = (Box<dyn Work>, Result<Arc<Layer>, Error>);

/// The picture that belongs to a [`Shot`].
enum Made {
    Is(Option<Arc<Layer>>),
    Comes(Receiver<Done>),
    /// The one before is shown for longer.
    AsBefore,
}

struct Pending {
    /// Without its picture.
    shot: Shot,
    made: Made,
    /// Whether it can be shown again.
    is_kept: bool,
}

/// A stage that does the same work to every picture.
pub struct Crew {
    /// The first is for this thread, the others wait for a picture.
    work: Vec<Box<dyn Work>>,
    /// Whether a picture comes out the same at another time.
    is_steady: bool,
    hands: Option<Hands>,
    count: u64,
    /// How many pictures there was something to do for.
    given: usize,
    /// The bytes of the largest picture so far.
    weight: u64,
    pending: VecDeque<Pending>,
    /// A picture that is shown several times is only changed once: the last one
    /// that came in, if there can be more of it, and the last that came out.
    last: Option<Arc<Layer>>,
    last_made: Option<Arc<Layer>>,
}

impl Crew {
    /// `is_steady` says whether a picture comes out the same at all times.
    pub fn new(is_steady: bool, work: Box<dyn Work>) -> Self {
        Crew {
            work: vec![work],
            is_steady,
            hands: None,
            count: 0,
            given: 0,
            weight: 1,
            pending: VecDeque::new(),
            last: None,
            last_made: None,
        }
    }

    /// How many pictures can be in work at the same time.
    ///
    /// The first ones go through at once, and only then there are more of them:
    /// whoever wants a single picture does not have to wait for others.
    fn room(&self) -> usize {
        let Some(Hands(shared)) = &self.hands else {
            return 0;
        };
        if shared.threads == 1 {
            return 0;
        }
        // Each is there before and after the work.
        let bytes = 2 * self.weight * shared.crews.load(Ordering::Relaxed).max(1);
        let most = usize::try_from(MOST_IN_WORK / bytes).unwrap_or(usize::MAX).max(1);
        shared.threads.min(most).min(self.given / 2)
    }

    fn start(&mut self, layer: Arc<Layer>, moment: Moment) -> Result<Made, Failure> {
        self.weight = self.weight.max(layer.weight());
        self.given += 1;
        let change = move |work: &mut dyn Work, layer: Arc<Layer>| {
            let mut changed = Arc::unwrap_or_clone(layer);
            work.run(&mut changed, moment).map(|()| Arc::new(changed))
        };
        let hands = self.hands.as_ref().filter(|_| self.room() > 0);
        let Some(hands) = hands else {
            return Ok(Made::Is(Some(change(&mut *self.work[0], layer)?)));
        };
        let mut work = match self.work.len() {
            1 => self.work[0].another(),
            _ => self.work.pop().expect("there are two"),
        };
        let (sender, receiver) = channel();
        hands.give(Box::new(move || {
            let made = change(&mut *work, layer);
            // Nobody waits for it any more when the output is complete.
            let _ = sender.send((work, made));
        }));
        Ok(Made::Comes(receiver))
    }

    /// Give out the first of those in work.
    fn give(&mut self, out: &mut VecDeque<Shot>) -> Result<(), Failure> {
        let Some(Pending { mut shot, made, is_kept }) = self.pending.pop_front() else {
            return Ok(());
        };
        shot.layer = match made {
            Made::Is(layer) => layer,
            Made::AsBefore => {
                shot.layer = self.last_made.clone();
                out.push_back(shot);
                return Ok(());
            }
            Made::Comes(done) => {
                let (work, layer) = done
                    .recv()
                    .map_err(|_| Failure::from(Error::Spec("a filter has stopped".into())))?;
                self.work.push(work);
                Some(layer?)
            }
        };
        if let Some(layer) = &shot.layer {
            self.weight = self.weight.max(layer.weight());
        }
        self.last_made = shot.layer.clone().filter(|_| is_kept);
        out.push_back(shot);
        Ok(())
    }
}

impl Stage for Crew {
    fn push(&mut self, mut shot: Shot, out: &mut VecDeque<Shot>) -> Result<(), Failure> {
        let moment = Moment { count: self.count, time: shot.seconds() };
        self.count += 1;
        let (made, is_kept) = match shot.layer.take() {
            None => (Made::Is(None), false),
            Some(layer) if self.last.as_ref().is_some_and(|last| Arc::ptr_eq(last, &layer)) => {
                (Made::AsBefore, true)
            }
            Some(layer) => {
                let is_kept = self.is_steady && Arc::strong_count(&layer) > 1;
                self.last = is_kept.then(|| Arc::clone(&layer));
                (self.start(layer, moment)?, is_kept)
            }
        };
        self.pending.push_back(Pending { shot, made, is_kept });
        while self.pending.len() > self.room() {
            self.give(out)?;
        }
        Ok(())
    }

    fn finish(&mut self, end: i64, out: &mut VecDeque<Shot>) -> Result<i64, Failure> {
        while !self.pending.is_empty() {
            self.give(out)?;
        }
        Ok(end)
    }

    fn use_hands(&mut self, hands: &Hands) {
        hands.0.crews.fetch_add(1, Ordering::Relaxed);
        self.hands = Some(hands.clone());
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use lite_encoder::filter::{Picture, PixelFormat};

    use super::*;

    fn layer(value: u8) -> Arc<Layer> {
        let mut picture = Picture::new(PixelFormat::Gray, 4, 4).unwrap();
        picture.planes[0].fill(value);
        Arc::new(Layer::new(picture, None))
    }

    fn shot(time: i64, layer: Option<Arc<Layer>>) -> Shot {
        Shot { time, layer, is_key: false, tags: None }
    }

    /// Adds 100, and takes longer for some pictures than for others.
    fn slow(layer: &mut Layer, moment: Moment) -> Result<(), Error> {
        std::thread::sleep(Duration::from_millis(7 - moment.count * 3 % 7));
        let value = &mut layer.picture.planes[0];
        if value[0] == 99 {
            return Err(Error::Spec("not this one".into()));
        }
        value.iter_mut().for_each(|value| *value += 100);
        Ok(())
    }

    fn crew(threads: usize) -> Crew {
        let mut crew = Crew::new(true, Box::new(slow));
        crew.use_hands(&Hands::new(threads));
        crew
    }

    /// The time and the value of each.
    fn seen(out: &VecDeque<Shot>) -> Vec<(i64, Option<u8>)> {
        out.iter().map(|shot| (shot.time, shot.layer.as_ref().map(|l| l.picture.planes[0][0]))).collect()
    }

    #[test]
    fn pictures_come_out_in_their_order() {
        for threads in [1, 2, 5, 16] {
            let (mut crew, mut out) = (crew(threads), VecDeque::new());
            let mut held = Vec::new();
            for n in 0..40 {
                crew.push(shot(n, Some(layer(n as u8))), &mut out).unwrap();
                held.push(n as usize + 1 - out.len());
            }
            // Whoever wants one picture does not wait for the next one, and later
            // there is one in work for each thread.
            assert_eq!(held[0], 0, "{threads} threads");
            assert!(held.iter().enumerate().all(|(n, held)| *held <= n.div_ceil(2)), "{held:?}");
            assert_eq!(held[39], if threads == 1 { 0 } else { threads });
            assert_eq!(crew.finish(77, &mut out).unwrap(), 77);
            let expected: Vec<_> = (0..40).map(|n| (n, Some(n as u8 + 100))).collect();
            assert_eq!(seen(&out), expected, "{threads} threads");
        }
    }

    #[test]
    fn a_picture_that_is_shown_again_is_changed_once() {
        let (mut crew, mut out) = (crew(4), VecDeque::new());
        let pictures = [layer(1), layer(2), layer(3)];
        for n in 0..30 {
            crew.push(shot(n, Some(Arc::clone(&pictures[n as usize / 10]))), &mut out).unwrap();
        }
        crew.finish(30, &mut out).unwrap();
        let expected: Vec<_> = (0..30).map(|n| (n, Some(101 + n as u8 / 10))).collect();
        assert_eq!(seen(&out), expected);
        let layers: Vec<_> = out.iter().map(|shot| shot.layer.as_ref().unwrap()).collect();
        assert!(layers.windows(2).enumerate().all(|(n, two)| Arc::ptr_eq(two[0], two[1]) == (n % 10 != 9)));
        // The ones that came in are what they were.
        assert_eq!(pictures[0].picture.planes[0][0], 1);
    }

    #[test]
    fn times_alone_pass_at_once() {
        let (mut crew, mut out) = (crew(4), VecDeque::new());
        (0..20).for_each(|n| crew.push(shot(n, None), &mut out).unwrap());
        assert_eq!(out.len(), 20);
    }

    #[test]
    fn a_failure_comes_after_the_pictures_before_it() {
        let (mut crew, mut out) = (crew(4), VecDeque::new());
        let mut made = (0..30).map(|n| {
            crew.push(shot(n, Some(layer(if n == 12 { 99 } else { 0 }))), &mut out)
        });
        assert!(made.any(|made| made.is_err_and(|failure| failure.message.contains("not this one"))));
        drop(made);
        assert_eq!(out.len(), 12);
    }

    #[test]
    fn results_come_back_in_their_order() {
        for threads in [1, 2, 7] {
            let (mut row, mut made) = (Row::new(threads), Vec::new());
            for n in 0..30_u64 {
                let job = move || {
                    std::thread::sleep(Duration::from_millis(5 - n % 5));
                    n
                };
                made.extend(row.push(1, job).unwrap());
                assert!(made.len() as u64 + threads as u64 > n);
            }
            while let Some(n) = row.next().unwrap() {
                made.push(n);
            }
            assert!(made.iter().copied().eq(0..30), "{threads} threads: {made:?}");
        }
        let mut row = Row::new(3);
        assert_eq!(row.push(MOST_IN_WORK, || 1).unwrap(), None);
        // There is no room for a second one next to it.
        assert_eq!(row.push(MOST_IN_WORK, || 2).unwrap(), Some(1));
        let mut row = Row::<u8>::new(2);
        assert_eq!(row.push(1, || panic!("on purpose")).unwrap(), None);
        assert!(row.next().is_err());
    }

    #[test]
    fn large_pictures_are_not_all_in_memory() {
        let mut crew = crew(16);
        (crew.given, crew.weight) = (100, 100 << 20);
        assert_eq!(crew.room(), 1);
        crew.weight = 16 << 20;
        assert_eq!(crew.room(), 12);
        // Another filter with the same threads.
        let hands = crew.hands.clone().unwrap();
        Crew::new(true, Box::new(slow)).use_hands(&hands);
        assert_eq!(crew.room(), 6);
    }
}
