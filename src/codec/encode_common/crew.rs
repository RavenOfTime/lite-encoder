//! The threads of an encoder. They stay for as long as it does, because
//! starting threads for every picture takes as long as coding a small one.

use std::any::Any;
use std::collections::VecDeque;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{Builder, JoinHandle};

/// Something that several threads can do together, in pieces.
pub(crate) trait Work: Send + Sync + 'static {
    /// Takes a piece, if there is one that can be done now. Threads that find
    /// none sleep until [`Crew::tell`] is called.
    fn take(self: Arc<Self>) -> Option<Piece>;

    /// Whether [`Self::take`] would find one.
    fn has_piece(&self) -> bool;
}

/// What a thread keeps from one piece of work to the next, such as buffers.
/// Every encoder has a kind of its own.
#[derive(Default)]
pub(crate) struct Locker(Option<Box<dyn Any + Send>>);

impl Locker {
    /// What is in it, or a new one if there is nothing of this kind.
    pub(crate) fn get<T: Default + Send + 'static>(&mut self) -> &mut T {
        if !self.0.as_ref().is_some_and(|kept| kept.is::<T>()) {
            self.0 = Some(Box::<T>::default());
        }
        self.0.as_mut().and_then(|kept| kept.downcast_mut()).expect("put in just now")
    }
}

/// Once done, the thread looks for the next one.
pub(crate) type Piece = Box<dyn FnOnce(&mut Locker) + Send>;

/// The threads that help the one that calls the encoder, and what they do.
pub(crate) struct Crew {
    desk: Arc<Desk>,
    helpers: Vec<JoinHandle<()>>,
}

/// Where threads come for work.
#[derive(Default)]
pub(crate) struct Desk {
    jobs: Mutex<Jobs>,
    news: Condvar,
    /// How many threads wait for news.
    asleep: AtomicUsize,
}

#[derive(Default)]
struct Jobs {
    /// The most urgent one first.
    open: VecDeque<Arc<dyn Work>>,
    over: bool,
}

impl Jobs {
    fn has_piece(&self) -> bool {
        self.open.iter().any(|job| job.has_piece())
    }
}

impl Desk {
    fn jobs(&self) -> MutexGuard<'_, Jobs> {
        self.jobs.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Wakes a thread if one sleeps and there is something for it to do.
    ///
    /// To be called after a change that may have made a new piece possible,
    /// unless the thread that made it comes back for another piece at once.
    /// No sleeper misses it: one that goes to sleep first counts itself, then
    /// looks for work, and holds the lock until it sleeps. So either it sees
    /// the change, or it is counted here.
    pub(crate) fn tell(&self) {
        if self.asleep.load(Ordering::SeqCst) > 0 && self.jobs().has_piece() {
            self.news.notify_one();
        }
    }

    /// Wakes everyone: something is finished that threads may wait for.
    pub(crate) fn tell_all(&self) {
        drop(self.jobs());
        self.news.notify_all();
    }

    /// Does one piece after the other until `done` says so, or everything is
    /// over.
    fn work(&self, locker: &mut Locker, done: impl Fn() -> bool) {
        let mut jobs = self.jobs();
        loop {
            let finished = done() || jobs.over;
            if !finished {
                if let Some(piece) = jobs.open.iter().find_map(|job| Arc::clone(job).take()) {
                    self.pass_on(&jobs);
                    drop(jobs);
                    stumble();
                    piece(locker);
                    jobs = self.jobs();
                    continue;
                }
                self.asleep.fetch_add(1, Ordering::SeqCst);
                if !jobs.has_piece() && !done() {
                    jobs = self.news.wait(jobs).unwrap_or_else(PoisonError::into_inner);
                }
                self.asleep.fetch_sub(1, Ordering::SeqCst);
                continue;
            }
            // This one may have been woken for a piece it does not take.
            self.pass_on(&jobs);
            return;
        }
    }

    /// Wakes one more if there is more to do. One wakes the next that way,
    /// and never more than there are pieces.
    fn pass_on(&self, jobs: &Jobs) {
        if self.asleep.load(Ordering::SeqCst) > 0 && jobs.has_piece() {
            self.news.notify_one();
        }
    }
}

impl Crew {
    /// `helpers` may be 0, and all of them get this name. Where the system has no more threads to give, it is
    /// fewer.
    pub(crate) fn new(helpers: usize, name: &str) -> Self {
        let desk = Arc::<Desk>::default();
        let helpers = (0..helpers).map_while(|_| {
            let desk = Arc::clone(&desk);
            let run = move || desk.work(&mut Locker::default(), || false);
            Builder::new().name(name.into()).spawn(run).ok()
        });
        Crew { helpers: helpers.collect(), desk }
    }

    pub(crate) fn desk(&self) -> &Arc<Desk> {
        &self.desk
    }

    /// Lets the helpers begin with something. It comes after what is there
    /// already, or before all of it if it is `urgent`.
    pub(crate) fn start<W: Work>(&self, work: &Arc<W>, urgent: bool) {
        let work: Arc<dyn Work> = Arc::<W>::clone(work);
        let mut jobs = self.desk.jobs();
        if urgent {
            jobs.open.push_front(work);
        } else {
            jobs.open.push_back(work);
        }
        self.desk.pass_on(&jobs);
    }

    /// Forgets about it. Pieces that somebody is at are still finished.
    pub(crate) fn drop_job<W: Work>(&self, work: &Arc<W>) {
        let work = Arc::as_ptr(work).cast::<()>();
        self.desk.jobs().open.retain(|job| Arc::as_ptr(job).cast::<()>() != work);
    }

    /// Helps with everything there is until `done` says that what the caller
    /// waits for is finished.
    pub(crate) fn help_until(&self, locker: &mut Locker, done: impl Fn() -> bool) {
        self.desk.work(locker, done);
    }
}

impl Drop for Crew {
    fn drop(&mut self) {
        self.desk.jobs().over = true;
        self.desk.tell_all();
        for helper in self.helpers.drain(..) {
            let _ = helper.join();
        }
    }
}

/// Keeps the first panic of any thread, so that the others can come to an end
/// and the caller hears of it.
#[derive(Default)]
pub(crate) struct Mishap(Mutex<Option<Box<dyn Any + Send>>>);

impl Mishap {
    /// Runs a piece of work. `None` if it panicked.
    pub(crate) fn guard<T>(&self, piece: impl FnOnce() -> T) -> Option<T> {
        match catch_unwind(AssertUnwindSafe(piece)) {
            Ok(done) => Some(done),
            Err(cause) => {
                self.0.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert(cause);
                None
            }
        }
    }

    /// Panics here if anyone did.
    pub(crate) fn pass_on(&self) {
        let cause = self.0.lock().unwrap_or_else(PoisonError::into_inner).take();
        if let Some(cause) = cause {
            resume_unwind(cause);
        }
    }
}

/// Takes something out of an `Arc` that others are about to let go of. `None`
/// if they do not soon.
pub(crate) fn reclaim<T>(mut shared: Arc<T>) -> Option<T> {
    for _ in 0..100 {
        shared = match Arc::try_unwrap(shared) {
            Ok(alone) => return Some(alone),
            Err(shared) => shared,
        };
        std::thread::yield_now();
    }
    None
}

/// A place where a thread may lose time. Only tests make use of it, to have
/// threads meet in orders that hardly ever come up by themselves.
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn stumble() {}

#[cfg(test)]
pub(crate) use shaky::stumble;

#[cfg(test)]
pub(crate) mod shaky {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::time::Duration;

    /// Threads sleep every so many times on average, or never at 0.
    pub(crate) static STUMBLES: AtomicU32 = AtomicU32::new(0);

    pub(crate) fn stumble() {
        static THREADS: AtomicU32 = AtomicU32::new(1);
        thread_local!(static RANDOM: Cell<u32> = {
            Cell::new(THREADS.fetch_add(1, Ordering::Relaxed).wrapping_mul(0x9e37_79b9) | 1)
        });
        let every = STUMBLES.load(Ordering::Relaxed);
        if every == 0 {
            return;
        }
        let mut x = RANDOM.get();
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        RANDOM.set(x);
        if x.is_multiple_of(every) {
            std::thread::sleep(Duration::from_micros(u64::from(x >> 8) % 400));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A hundred pieces, of which each can only be taken once the one ten
    /// before it is done.
    struct Count {
        next: AtomicUsize,
        done: AtomicUsize,
        mishap: Mishap,
        bad: usize,
        desk: Arc<Desk>,
    }

    impl Work for Count {
        fn take(self: Arc<Self>) -> Option<Piece> {
            if !self.has_piece() {
                return None;
            }
            // Taken one at a time, because the lock of the desk is held.
            self.next.fetch_add(1, Ordering::SeqCst);
            Some(Box::new(move |_| {
                self.mishap.guard(|| {
                    assert_ne!(self.done.load(Ordering::SeqCst), self.bad, "a bad one");
                });
                if self.done.fetch_add(1, Ordering::SeqCst) == 99 {
                    self.desk.tell_all();
                }
            }))
        }

        fn has_piece(&self) -> bool {
            self.next.load(Ordering::SeqCst) < 100.min(self.done.load(Ordering::SeqCst) + 10)
        }
    }

    fn count(helpers: usize, bad: usize) -> Vec<Arc<Count>> {
        let crew = Crew::new(helpers, "helper");
        let mut locker = Locker::default();
        let (mut all, mut pending) = (Vec::new(), VecDeque::new());
        for i in 0..40 {
            let zero = || AtomicUsize::new(0);
            let (mishap, desk) = (Mishap::default(), Arc::clone(crew.desk()));
            let work = Arc::new(Count { next: zero(), done: zero(), mishap, bad, desk });
            crew.start(&work, i % 5 == 0);
            pending.push_back(work);
            if pending.len() == 3 || i > 37 {
                let first = pending.pop_front().expect("one was put in");
                crew.help_until(&mut locker, || first.done.load(Ordering::SeqCst) == 100);
                crew.drop_job(&first);
                all.push(first);
            }
        }
        for rest in pending {
            crew.help_until(&mut locker, || rest.done.load(Ordering::SeqCst) == 100);
            crew.drop_job(&rest);
            all.push(rest);
        }
        all
    }

    #[test]
    fn all_of_the_work_is_done_with_any_number_of_helpers() {
        for helpers in [0, 1, 5] {
            let all = count(helpers, 1000);
            assert_eq!(all.len(), 40);
            for work in all {
                work.mishap.pass_on();
                assert!(reclaim(work).is_some());
            }
        }
    }

    #[test]
    #[should_panic(expected = "a bad one")]
    fn a_panic_reaches_the_caller() {
        count(3, 50).iter().for_each(|work| work.mishap.pass_on());
    }
}
