//! How many threads work at the same time, however many there are.
//!
//! A job that waits for another one keeps its thread. So that a processor does
//! not wait with it, there are more threads than processors, and each works
//! only while it has one of as many *turns* as there should be threads at
//! work. It gives its turn away while it waits.
//!
//! Whoever waits for something without giving the turn away can stop
//! everything: the others may have no turn left to do what is waited for.

use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

pub struct Turns {
    free: Mutex<usize>,
    /// Someone gave a turn away.
    given: Condvar,
}

/// The right to work. Dropping it gives it away, also if there is a panic.
pub struct Turn<'a>(&'a Turns);

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        self.0.give();
    }
}

impl Turns {
    pub fn new(count: usize) -> Turns {
        Turns { free: Mutex::new(count), given: Condvar::new() }
    }

    /// Does `work` as soon as there is a turn for it.
    pub fn work<R>(&self, work: impl FnOnce() -> R) -> R {
        self.take();
        let _turn = Turn(self);
        work()
    }

    /// A turn that nobody uses, if there is one.
    pub fn spare(&self) -> Option<Turn<'_>> {
        let mut free = self.lock();
        *free = free.checked_sub(1)?;
        Some(Turn(self))
    }

    /// Waits for something in the middle of [`Self::work`], while others work.
    #[cold]
    pub fn pause<R>(&self, wait: impl FnOnce() -> R) -> R {
        self.give();
        let result = wait();
        self.take();
        result
    }

    fn take(&self) {
        let mut free = self.lock();
        while *free == 0 {
            free = self.given.wait(free).unwrap_or_else(PoisonError::into_inner);
        }
        *free -= 1;
    }

    fn give(&self) {
        *self.lock() += 1;
        self.given.notify_one();
    }

    /// Nothing can panic while it is locked.
    fn lock(&self) -> MutexGuard<'_, usize> {
        self.free.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc;
    use std::time::Duration;

    #[test]
    fn no_more_work_at_a_time_than_there_are_turns() {
        let (turns, working, most) = (Turns::new(2), AtomicUsize::new(0), AtomicUsize::new(0));
        let step = || {
            most.fetch_max(working.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(1));
            working.fetch_sub(1, Ordering::SeqCst);
        };
        std::thread::scope(|scope| {
            for _ in 0..6 {
                scope.spawn(|| {
                    turns.work(|| {
                        for _ in 0..5 {
                            step();
                            turns.pause(|| std::thread::sleep(Duration::from_millis(1)));
                        }
                    })
                });
            }
        });
        assert_eq!(most.load(Ordering::SeqCst), 2);
        assert_eq!(*turns.lock(), 2);
    }

    #[test]
    fn whoever_waits_lets_the_others_work() {
        let turns = Turns::new(1);
        let (sender, receiver) = mpsc::channel();
        std::thread::scope(|scope| {
            let first = scope.spawn(|| {
                let wait = move || receiver.recv_timeout(Duration::from_secs(60));
                turns.work(|| turns.pause(wait))
            });
            scope.spawn(|| turns.work(move || sender.send(7).unwrap()));
            assert_eq!(first.join().unwrap(), Ok(7));
        });
    }

    #[test]
    fn a_spare_turn_is_one_that_nobody_has() {
        let turns = Turns::new(2);
        turns.work(|| {
            let spare = turns.spare();
            assert!(spare.is_some() && turns.spare().is_none());
            drop(spare);
            assert!(turns.spare().is_some());
        });
        assert_eq!(*turns.lock(), 2);
    }

    #[test]
    fn a_panic_gives_the_turn_away() {
        let turns = Turns::new(1);
        let work = std::panic::AssertUnwindSafe(|| turns.work(|| panic!("on purpose")));
        assert!(std::panic::catch_unwind(work).is_err());
        assert_eq!(turns.work(|| 3), 3);
    }
}
