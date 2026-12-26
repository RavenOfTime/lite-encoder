//! Decoding several pictures at the same time, for any codec.
//!
//! A picture that others predict from is published in *bands*: groups of whole
//! rows, each handed over once and never changed afterwards. A picture that
//! needs a row of another one waits for its band, so it can start long before
//! the other one is finished. This module has the parts of that which do not
//! depend on a codec:
//!
//! - [`Bands`]: a picture's bands as everyone reads them, and [`BandWriter`],
//!   the only way to publish one.
//! - [`Stash`]: buffers waiting to be used again.
//! - [`Workers`]: the threads, and [`Task`], the result of one job.
//!
//! # Why this cannot deadlock
//!
//! Jobs are handed in in decoding order and start in that order: there is one
//! queue, and a free thread always takes its oldest entry. A picture only
//! refers to pictures that come before it in decoding order. So whenever a job
//! waits, it waits for a job that has already started and has a thread of its
//! own. The oldest unfinished job therefore waits for nobody and finishes;
//! then the same holds for the next one. This does not depend on how many
//! threads there are.
//!
//! It does depend on every band being published in the end. [`BandWriter`]
//! sees to that: however a job ends (an error, a panic, being cancelled, or
//! never having run at all), dropping its writer publishes what is missing.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread::JoinHandle;

use crate::Error;

/// Buffers waiting to be used again.
///
/// A picture's buffers are megabytes, and fresh memory costs a page fault for
/// every four kilobytes of it.
#[derive(Debug)]
pub struct Stash<T> {
    spare: Mutex<Vec<T>>,
}

impl<T> Default for Stash<T> {
    fn default() -> Self {
        Self {
            spare: Mutex::new(Vec::new()),
        }
    }
}

impl<T> Stash<T> {
    pub fn take(&self) -> Option<T> {
        self.lock().pop()
    }

    pub fn put(&self, buffer: T) {
        self.lock().push(buffer);
    }

    pub fn len(&self) -> usize {
        self.lock().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// A panic cannot leave a list of buffers half changed, so a lock that a
    /// panicking thread held is as good as any other.
    fn lock(&self) -> MutexGuard<'_, Vec<T>> {
        self.spare.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The bands of one picture, each readable from the moment it is published.
///
/// When the last holder lets go of the picture, its bands go back to the
/// [`Stash`] they came from. Taking them out needs the picture to itself, so a
/// buffer cannot be used again while anyone can still read it: a reader holds
/// an `Arc` of the picture, and `drop` runs after the last one is gone.
#[derive(Debug)]
pub struct Bands<T> {
    cells: Vec<OnceLock<T>>,
    stash: Arc<Stash<T>>,
}

impl<T> Bands<T> {
    /// A picture of `count` bands, none of them published, and its writer.
    ///
    /// `blank` makes the band at an index for a job that ends before it got
    /// there.
    pub fn new(
        count: usize,
        stash: Arc<Stash<T>>,
        blank: impl Fn(usize) -> T + Send + 'static,
    ) -> (Arc<Self>, BandWriter<T>) {
        let bands = Arc::new(Self {
            cells: std::iter::repeat_with(OnceLock::new).take(count).collect(),
            stash,
        });
        let writer = BandWriter {
            bands: Arc::clone(&bands),
            next: 0,
            blank: Box::new(blank),
        };
        (bands, writer)
    }

    /// The band at `index`, waiting for it if it is not there yet.
    #[inline]
    pub fn wait(&self, index: usize) -> &T {
        let cell = &self.cells[index];
        match cell.get() {
            Some(band) => band,
            None => wait_for(cell),
        }
    }

    /// The band at `index` if it is there already.
    pub fn get(&self, index: usize) -> Option<&T> {
        self.cells[index].get()
    }

    pub fn len(&self) -> usize {
        self.cells.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }
}

#[cold]
fn wait_for<T>(cell: &OnceLock<T>) -> &T {
    cell.wait()
}

impl<T> Drop for Bands<T> {
    fn drop(&mut self) {
        for band in self.cells.iter_mut().filter_map(OnceLock::take) {
            self.stash.put(band);
        }
    }
}

/// Publishes the bands of one picture, from the first to the last.
///
/// Dropping it publishes the bands that are still missing as blank ones, so
/// nobody waits forever for a picture whose decoding went wrong.
pub struct BandWriter<T> {
    bands: Arc<Bands<T>>,
    next: usize,
    blank: Box<dyn Fn(usize) -> T + Send>,
}

impl<T> BandWriter<T> {
    /// A used buffer to fill, if there is one.
    pub fn spare(&self) -> Option<T> {
        self.bands.stash.take()
    }

    /// Publishes the next band. From here on nobody can change it.
    pub fn publish(&mut self, band: T) {
        let published = self.bands.cells[self.next].set(band).is_ok();
        debug_assert!(published, "only the writer publishes, and each band once");
        self.next += 1;
    }
}

impl<T> Drop for BandWriter<T> {
    fn drop(&mut self) {
        while self.next < self.bands.len() {
            self.publish((self.blank)(self.next));
        }
    }
}

impl<T> std::fmt::Debug for BandWriter<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BandWriter")
            .field("next", &self.next)
            .field("bands", &self.bands.len())
            .finish()
    }
}

/// Tells a running job that nobody wants its result any more.
#[derive(Debug, Clone, Default)]
pub struct Stop(Arc<AtomicBool>);

impl Stop {
    pub fn set(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    pub fn is_set(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }

    /// An error once the job should stop. A job calls this every row or so;
    /// the error itself never reaches anyone.
    pub fn check(&self) -> Result<(), Error> {
        if self.is_set() {
            Err(Error::Decode("the decoding of this picture was cancelled".into()))
        } else {
            Ok(())
        }
    }
}

/// How many threads a decoder asked for `threads` uses. 0 means as many as keep
/// every available processor busy: one and a half per processor, because about
/// a third of the pictures being worked on are waiting for rows of the pictures
/// they refer to.
pub fn thread_count(threads: usize) -> usize {
    match threads {
        0 => std::thread::available_parallelism().map_or(1, |count| match count.get() {
            1 => 1,
            count => count + count.div_ceil(2),
        }),
        threads => threads,
    }
}

type Job = Box<dyn FnOnce() + Send>;

/// The threads that decode pictures, or none, when each job runs right where
/// it is handed in.
///
/// Dropping it waits for all threads to end. Jobs that were not cancelled
/// before that, by dropping their [`Task`], run to their end first.
#[derive(Debug, Default)]
pub struct Workers {
    queue: Option<mpsc::Sender<Job>>,
    threads: Vec<JoinHandle<()>>,
}

impl Workers {
    /// `count` threads. With fewer than two there is nothing to gain from a
    /// thread, so jobs then run on the caller's.
    pub fn new(count: usize) -> Self {
        if count < 2 {
            return Self::default();
        }
        let (queue, jobs) = mpsc::channel::<Job>();
        let jobs = Arc::new(Mutex::new(jobs));
        let threads: Vec<_> = (0..count)
            .map_while(|number| {
                let jobs = Arc::clone(&jobs);
                std::thread::Builder::new()
                    .name(format!("picture-{number}"))
                    .spawn(move || work(&jobs))
                    .ok()
            })
            .collect();
        // A system that gives us no threads at all still gets its pictures.
        let queue = (!threads.is_empty()).then_some(queue);
        Self { queue, threads }
    }

    /// How many jobs can make progress at once, which is also how many are
    /// worth handing in at a time.
    pub fn at_once(&self) -> usize {
        self.threads.len().max(1)
    }

    /// Runs `job` after all jobs handed in before it have started.
    ///
    /// On a thread of ours, a panic in the job becomes its error. Without
    /// threads it passes through to the caller like any other.
    pub fn run<R: Send + 'static>(
        &self,
        job: impl FnOnce(&Stop) -> Result<R, Error> + Send + 'static,
    ) -> Task<R> {
        let stop = Stop::default();
        let Some(queue) = &self.queue else {
            return Task {
                result: Some(job(&stop)),
                running: None,
                stop,
            };
        };
        let (sender, running) = mpsc::channel();
        let flag = stop.clone();
        let work = move || {
            // `job` moves into the call or is dropped, so everything it holds
            // is let go before anyone hears about the result.
            let result = match flag.check() {
                Ok(()) => catch_unwind(AssertUnwindSafe(|| job(&flag)))
                    .unwrap_or_else(|panic| Err(panic_error(panic.as_ref()))),
                Err(stopped) => {
                    drop(job);
                    Err(stopped)
                }
            };
            // Nobody listens any more if the task was dropped.
            let _ = sender.send(result);
        };
        // The threads only end when the queue does, so this cannot fail; if it
        // did, the dropped sender would turn into an error in `Task::wait`.
        let _ = queue.send(Box::new(work));
        Task {
            result: None,
            running: Some(running),
            stop,
        }
    }
}

impl Drop for Workers {
    fn drop(&mut self) {
        // Closing the queue ends each thread at its next look at it.
        self.queue = None;
        for thread in self.threads.drain(..) {
            // Panics were caught in the job already.
            let _ = thread.join();
        }
    }
}

/// One thread: takes the oldest job, runs it, and again until the queue is
/// closed and empty.
fn work(jobs: &Mutex<mpsc::Receiver<Job>>) {
    loop {
        let job = jobs.lock().unwrap_or_else(PoisonError::into_inner).recv();
        match job {
            Ok(job) => job(),
            Err(mpsc::RecvError) => return,
        }
    }
}

fn panic_error(panic: &(dyn std::any::Any + Send)) -> Error {
    let message = panic
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("no message");
    Error::Decode(format!("the decoder panicked: {message}"))
}

/// A job that was handed in. Dropping it cancels the job.
#[derive(Debug)]
pub struct Task<R> {
    result: Option<Result<R, Error>>,
    running: Option<mpsc::Receiver<Result<R, Error>>>,
    stop: Stop,
}

impl<R> Task<R> {
    /// Whether the result is there, so that [`Self::wait`] will not wait.
    pub fn is_done(&mut self) -> bool {
        if self.result.is_none() {
            self.result = match self.running.as_ref().map(mpsc::Receiver::try_recv) {
                Some(Ok(result)) => Some(result),
                Some(Err(mpsc::TryRecvError::Empty)) => None,
                Some(Err(mpsc::TryRecvError::Disconnected)) | None => Some(Err(no_result())),
            };
        }
        self.result.is_some()
    }

    /// Tells the job to stop early. Its result is an error then, unless it was
    /// done already.
    pub fn cancel(&self) {
        self.stop.set();
    }

    /// The job's result, waiting for it if needed.
    pub fn wait(mut self) -> Result<R, Error> {
        if let Some(result) = self.result.take() {
            return result;
        }
        self.running
            .take()
            .and_then(|running| running.recv().ok())
            .unwrap_or_else(|| Err(no_result()))
    }
}

impl<R> Drop for Task<R> {
    fn drop(&mut self) {
        self.cancel();
    }
}

fn no_result() -> Error {
    Error::Decode("a decoding thread ended without a result".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    /// Bands of one number each, blank ones 0.
    fn numbers(count: usize, stash: &Arc<Stash<u32>>) -> (Arc<Bands<u32>>, BandWriter<u32>) {
        Bands::new(count, Arc::clone(stash), |_| 0)
    }

    #[test]
    fn a_reader_waits_for_the_band_it_asks_for() {
        let (bands, mut writer) = numbers(2, &Arc::default());
        let reader = {
            let bands = Arc::clone(&bands);
            std::thread::spawn(move || (*bands.wait(1), bands.get(0).copied()))
        };
        std::thread::sleep(Duration::from_millis(20));
        assert!(bands.get(0).is_none());
        writer.publish(7);
        assert_eq!(bands.get(0), Some(&7));
        assert!(!reader.is_finished(), "band 1 is not there yet");
        writer.publish(8);
        assert_eq!(reader.join().unwrap(), (8, Some(7)));
    }

    #[test]
    fn dropping_the_writer_publishes_the_missing_bands_blank() {
        let (bands, mut writer) = numbers(3, &Arc::default());
        writer.publish(5);
        drop(writer);
        assert_eq!([0, 1, 2].map(|index| *bands.wait(index)), [5, 0, 0]);
    }

    #[test]
    fn buffers_come_back_only_after_the_last_reader() {
        let stash = Arc::default();
        let (bands, mut writer) = numbers(2, &stash);
        writer.publish(1);
        writer.publish(2);
        drop(writer);
        let reader = Arc::clone(&bands);
        drop(bands);
        assert!(stash.is_empty(), "a reader still holds the picture");
        drop(reader);
        assert_eq!(stash.len(), 2);
    }

    #[test]
    fn results_are_the_jobs_own_at_any_number_of_threads() {
        for threads in [0, 1, 2, 5] {
            let workers = Workers::new(threads);
            assert_eq!(workers.at_once(), threads.max(1));
            let tasks: Vec<_> = (0..20)
                .map(|number| {
                    workers.run(move |_| match number % 3 {
                        0 => Err(Error::Decode(format!("job {number}"))),
                        _ => Ok(number),
                    })
                })
                .collect();
            for (number, task) in tasks.into_iter().enumerate() {
                match task.wait() {
                    Ok(result) => assert_eq!(result, number),
                    Err(error) => {
                        assert_eq!(number % 3, 0);
                        assert!(error.to_string().contains(&format!("job {number}")));
                    }
                }
            }
        }
    }

    /// A chain in which every job waits for the one before it, longer than
    /// there are threads.
    #[test]
    fn a_long_chain_of_waiting_jobs_finishes() {
        let workers = Workers::new(3);
        let stash = Arc::default();
        let (mut before, mut first) = numbers(4, &stash);
        for number in 1..=4 {
            first.publish(number);
        }
        let mut tasks = Vec::new();
        for _ in 0..50 {
            let (bands, mut writer) = numbers(4, &stash);
            let reference = std::mem::replace(&mut before, bands);
            tasks.push(workers.run(move |_| {
                for index in 0..4 {
                    writer.publish(reference.wait(index) + 1);
                }
                Ok(())
            }));
        }
        for task in tasks {
            task.wait().unwrap();
        }
        assert_eq!([0, 1, 2, 3].map(|index| *before.wait(index)), [51, 52, 53, 54]);
    }

    #[test]
    fn a_panic_is_the_jobs_error_and_leaves_nobody_waiting() {
        let workers = Workers::new(2);
        let (bands, mut writer) = numbers(3, &Arc::default());
        let failing = workers.run(move |_| -> Result<(), Error> {
            writer.publish(1);
            panic!("on purpose");
        });
        let waiting = workers.run(move |_| Ok(*bands.wait(2)));
        let error = failing.wait().unwrap_err().to_string();
        assert!(error.contains("on purpose"), "{error}");
        assert_eq!(waiting.wait().unwrap(), 0, "the missing band is a blank one");
        // Both threads are still there for more.
        let more: Vec<_> = (0..4).map(|n| workers.run(move |_| Ok(n))).collect();
        assert_eq!(more.into_iter().map(|t| t.wait().unwrap()).sum::<i32>(), 6);
    }

    #[test]
    fn dropping_everything_cancels_and_ends_the_threads() {
        let (started, ended) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let workers = Workers::new(2);
        let (bands, mut writer) = numbers(100_000, &Arc::default());
        let tasks: Vec<Task<()>> = (0..6)
            .map(|number| {
                let (started, ended) = (Arc::clone(&started), Arc::clone(&ended));
                let bands = Arc::clone(&bands);
                // The first job would take many rows of a millisecond each;
                // the others wait for its last one or never start.
                let mut own = (number == 0).then(|| std::mem::replace(&mut writer, numbers(0, &Arc::default()).1));
                workers.run(move |stop| {
                    started.fetch_add(1, Ordering::Relaxed);
                    let result = (|| loop {
                        stop.check()?;
                        match &mut own {
                            Some(writer) => writer.publish(1),
                            None => {
                                bands.wait(99_999);
                            }
                        }
                        std::thread::sleep(Duration::from_millis(1));
                    })();
                    ended.fetch_add(1, Ordering::Relaxed);
                    result
                })
            })
            .collect();
        while started.load(Ordering::Relaxed) < 2 {
            std::thread::sleep(Duration::from_millis(1));
        }
        drop(tasks);
        drop(workers);
        assert_eq!(ended.load(Ordering::Relaxed), 2, "only two had started");
    }
}
