//! A few threads that decode pictures, and who of them works while others wait.
//!
//! About a third of the pictures being decoded are waiting for rows of the
//! pictures they refer to. With as many of them as there are processors to use,
//! those would stand idle for as long. So there are more, and each works only
//! while it has one of a fixed number of *turns*: it gives its turn back before
//! it waits, and asks for one again when the wait is over. If several want one,
//! the oldest picture gets it, because the others wait for that one sooner or
//! later.
//!
//! # Why this cannot deadlock
//!
//! See [`frame_threads`](super::frame_threads) for the same without turns: whenever a
//! picture waits for a row, the picture that has it was started before. What is
//! new is that this one may be waiting for a turn. But no picture keeps its turn
//! while it waits for anything, so whoever has one gets to its end or to a wait,
//! and gives it back. It then goes to the oldest picture that wants it, and the
//! oldest one of all waits for no rows.

use std::cell::RefCell;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::{self, Thread};

use super::frame_threads::{Bands, Stop, Task, Workers};
use crate::Error;

/// Threads that keep a fixed number of processors busy with pictures.
#[derive(Debug, Default)]
pub struct Crew {
    workers: Workers,
    turns: Arc<Turns>,
}

impl Crew {
    /// A crew for `threads` processors, or for all there are if that is 0. With
    /// one, every job runs on the caller's thread.
    ///
    /// It has half as many threads again. No more than `threads` of them work at
    /// once.
    pub fn new(threads: usize) -> Self {
        let threads = match threads {
            0 => thread::available_parallelism().map_or(1, |count| count.get()),
            threads => threads,
        };
        let pictures = if threads == 1 { 1 } else { threads + threads.div_ceil(2) };
        Self { workers: Workers::new(pictures), turns: Arc::new(Turns::new(threads)) }
    }

    /// How many pictures are worth handing in at a time.
    pub fn at_once(&self) -> usize {
        self.workers.at_once()
    }

    /// Runs `job` after all jobs handed in before it have started, when it is
    /// its turn. Whatever it waits for, it should do that in [`pause`].
    pub fn run<R: Send + 'static>(
        &self,
        job: impl FnOnce(&Stop) -> Result<R, Error> + Send + 'static,
    ) -> Task<R> {
        let turn = self.turns.line_up();
        self.workers.run(move |stop| turn.run(|| job(stop)))
    }
}

/// The band at `index`. If it is not there yet, others get to work until it is.
#[inline(always)]
pub fn band<T>(bands: &Bands<T>, index: usize) -> &T {
    bands.get(index).unwrap_or_else(|| pause(|| bands.wait(index)))
}

/// A fixed number of turns, and who waits for one.
#[derive(Debug)]
struct Turns {
    state: Mutex<State>,
}

#[derive(Debug)]
struct State {
    free: usize,
    /// Those who wait: the number of their picture and their thread. Nobody
    /// waits while a turn is free.
    waiting: Vec<(u64, Thread)>,
    /// The number of the next picture.
    next: u64,
}

impl Default for Turns {
    fn default() -> Self {
        Self::new(1)
    }
}

impl Turns {
    fn new(count: usize) -> Self {
        let state = State { free: count.max(1), waiting: Vec::new(), next: 0 };
        Self { state: Mutex::new(state) }
    }

    /// The place in line of the next picture. Ask in decoding order.
    fn line_up(self: &Arc<Self>) -> Turn {
        let mut state = self.lock();
        let number = state.next;
        state.next += 1;
        drop(state);
        Turn { turns: Arc::clone(self), number }
    }

    fn take(&self, number: u64) {
        let mut state = self.lock();
        if state.free > 0 {
            state.free -= 1;
            return;
        }
        state.waiting.push((number, thread::current()));
        drop(state);
        // `give_back` takes us off the list and leaves its turn to us. A thread
        // can also wake up for no reason.
        loop {
            thread::park();
            if self.lock().waiting.iter().all(|&(waiting, _)| waiting != number) {
                return;
            }
        }
    }

    fn give_back(&self) {
        let mut state = self.lock();
        let oldest = (0..state.waiting.len()).min_by_key(|&index| state.waiting[index].0);
        match oldest {
            Some(index) => {
                let (_, thread) = state.waiting.swap_remove(index);
                drop(state);
                thread.unpark();
            }
            None => state.free += 1,
        }
    }

    /// Nothing panics while it holds the lock, so a poisoned one is as good as
    /// any other.
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A place in line for one picture.
#[derive(Debug, Clone)]
struct Turn {
    turns: Arc<Turns>,
    number: u64,
}

thread_local! {
    /// The turn this thread has, if it has one.
    static MINE: RefCell<Option<Turn>> = const { RefCell::new(None) };
}

impl Turn {
    /// Does `work` when it is its turn.
    fn run<R>(self, work: impl FnOnce() -> R) -> R {
        /// Gives the turn back however the work ends.
        struct End;
        impl Drop for End {
            fn drop(&mut self) {
                if let Some(turn) = MINE.take() {
                    turn.turns.give_back();
                }
            }
        }
        self.turns.take(self.number);
        MINE.set(Some(self));
        let _end = End;
        work()
    }
}

/// Lets others work during `wait`, if this thread has a turn.
#[cold]
pub fn pause<R>(wait: impl FnOnce() -> R) -> R {
    /// Takes a turn again however the wait ends.
    struct Resume(Option<Turn>);
    impl Drop for Resume {
        fn drop(&mut self) {
            if let Some(turn) = self.0.take() {
                turn.turns.take(turn.number);
                MINE.set(Some(turn));
            }
        }
    }
    let turn = MINE.take();
    if let Some(turn) = &turn {
        turn.turns.give_back();
    }
    let _resume = Resume(turn);
    wait()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{mpsc, Barrier};
    use std::time::Duration;

    /// Waits until so many threads stand in line.
    fn until_waiting(turns: &Turns, count: usize) {
        while turns.lock().waiting.len() < count {
            thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn no_more_work_at_a_time_than_there_are_turns() {
        let turns = Arc::new(Turns::new(3));
        let (now, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let work = || {
            most.fetch_max(now.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
            thread::sleep(Duration::from_millis(1));
            now.fetch_sub(1, Ordering::SeqCst);
        };
        thread::scope(|scope| {
            for _ in 0..12 {
                let turn = turns.line_up();
                scope.spawn(|| {
                    turn.run(|| {
                        for _ in 0..20 {
                            work();
                            pause(|| thread::sleep(Duration::from_micros(200)));
                        }
                    });
                });
            }
        });
        assert_eq!(most.into_inner(), 3);
        let state = turns.lock();
        assert_eq!((state.free, state.waiting.len()), (3, 0));
    }

    #[test]
    fn whoever_waits_lets_another_one_work() {
        let turns = Arc::new(Turns::new(1));
        let [first, second] = [turns.line_up(), turns.line_up()];
        let (send, receive) = mpsc::channel();
        thread::scope(|scope| {
            // The second one can only send if the first one lets it.
            scope.spawn(move || {
                first.run(|| {
                    scope.spawn(move || second.run(|| send.send(()).unwrap()));
                    pause(|| receive.recv_timeout(Duration::from_secs(60)).unwrap());
                });
            });
        });
        assert_eq!(turns.lock().free, 1);
    }

    #[test]
    fn the_oldest_picture_goes_first() {
        let turns = Arc::new(Turns::new(1));
        let line: Vec<Turn> = (0..5).map(|_| turns.line_up()).collect();
        let order = Mutex::new(Vec::new());
        let started = Barrier::new(2);
        thread::scope(|scope| {
            let mut line = line.into_iter().enumerate();
            let (_, first) = line.next().unwrap();
            let (order, turns, started) = (&order, &turns, &started);
            scope.spawn(move || {
                first.run(|| {
                    started.wait();
                    until_waiting(turns, 4);
                });
            });
            started.wait();
            // They get in line youngest first.
            for (waiting, (number, turn)) in line.rev().enumerate() {
                until_waiting(turns, waiting);
                scope.spawn(move || turn.run(|| order.lock().unwrap().push(number)));
            }
        });
        assert_eq!(order.into_inner().unwrap(), [1, 2, 3, 4]);
    }

    #[test]
    fn a_panic_gives_the_turn_back() {
        let turns = Arc::new(Turns::new(1));
        for waits in [false, true] {
            let panicked = catch_unwind(AssertUnwindSafe(|| {
                turns.line_up().run(|| {
                    if waits {
                        pause(|| panic!("while it waits"));
                    }
                    panic!("while it works");
                });
            }));
            assert!(panicked.is_err());
            assert_eq!(turns.lock().free, 1);
        }
        // Without a turn there is nothing to give back.
        assert_eq!(pause(|| 5), 5);
        assert_eq!(turns.lock().free, 1);
    }
}
