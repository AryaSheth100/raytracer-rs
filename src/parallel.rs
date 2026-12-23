//! Small helpers to spread array work over all cores. They run on the calling thread on the web.

#[cfg(not(target_arch = "wasm32"))]
fn thread_count() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get())
}

/// `f` over `items` on all cores, results in order.
pub fn map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    #[cfg(not(target_arch = "wasm32"))]
    if items.len() > 1 {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let next = AtomicUsize::new(0);
        let work = || {
            let mut out = Vec::new();
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(item) = items.get(i) else { break out };
                out.push((i, f(item)));
            }
        };
        let mut done: Vec<(usize, R)> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..thread_count().min(items.len())).map(|_| s.spawn(work)).collect();
            handles.into_iter().flat_map(|h| h.join().expect("worker panicked")).collect()
        });
        done.sort_unstable_by_key(|(i, _)| *i);
        return done.into_iter().map(|(_, r)| r).collect();
    }
    items.iter().map(f).collect()
}

/// `(0..len).map(f).collect()` on all cores.
pub fn collect<T: Copy + Send>(len: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    #[cfg(not(target_arch = "wasm32"))]
    if len >= 16_384 {
        let mut out: Vec<T> = Vec::with_capacity(len);
        let chunk = len.div_ceil(thread_count());
        std::thread::scope(|s| {
            for (c, slots) in out.spare_capacity_mut()[..len].chunks_mut(chunk).enumerate() {
                let f = &f;
                s.spawn(move || {
                    for (i, slot) in slots.iter_mut().enumerate() {
                        slot.write(f(c * chunk + i));
                    }
                });
            }
        });
        // SAFETY: the threads above wrote each of the first `len` slots; had one of them
        // panicked, `scope` would have panicked too.
        unsafe { out.set_len(len) };
        return out;
    }
    (0..len).map(f).collect()
}

/// Join `parts`; `f(offset, item)` converts each item, given where its part starts.
pub fn concat<T: Copy + Send + Sync>(parts: &[&[T]], f: impl Fn(usize, T) -> T + Sync) -> Vec<T> {
    let len = parts.iter().map(|p| p.len()).sum();
    let mut out: Vec<T> = Vec::with_capacity(len);
    #[cfg(not(target_arch = "wasm32"))]
    if len >= 16_384 && parts.len() > 1 {
        // Neighbouring parts share a thread.
        let per_thread = len.div_ceil(thread_count());
        std::thread::scope(|s| {
            let mut free = &mut out.spare_capacity_mut()[..len];
            let (mut first, mut offset) = (0, 0);
            while first < parts.len() {
                let (mut last, mut n) = (first, 0);
                while last < parts.len() && n < per_thread {
                    n += parts[last].len();
                    last += 1;
                }
                let (slots, rest) = free.split_at_mut(n);
                free = rest;
                let (group, f, mut start) = (&parts[first..last], &f, offset);
                s.spawn(move || {
                    let mut slots = slots.iter_mut();
                    for part in group {
                        for (item, slot) in part.iter().zip(&mut slots) {
                            slot.write(f(start, *item));
                        }
                        start += part.len();
                    }
                });
                first = last;
                offset += n;
            }
        });
        // SAFETY: the groups cover all parts, whose lengths add up to `len`.
        unsafe { out.set_len(len) };
        return out;
    }
    for part in parts {
        let offset = out.len();
        out.extend(part.iter().map(|item| f(offset, *item)));
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn same_as_sequential() {
        for n in [0usize, 1, 5, 16_384, 100_003] {
            assert_eq!(super::collect(n, |i| i * 3), (0..n).map(|i| i * 3).collect::<Vec<_>>());
            let items: Vec<usize> = (0..n).collect();
            assert_eq!(super::map(&items, |i| i + 1), (1..=n).collect::<Vec<_>>());
            for size in [1000, 7919] {
                let mut parts: Vec<&[usize]> = items.chunks(size).collect();
                parts.insert(parts.len() / 2, &[]);
                parts.push(&[]);
                let mut want = Vec::new();
                for p in &parts {
                    let offset = want.len();
                    want.extend(p.iter().map(|x| x + offset));
                }
                assert_eq!(super::concat(&parts, |offset, x| x + offset), want);
            }
        }
    }
}
