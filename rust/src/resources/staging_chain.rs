//! Three-phase staging-buffer state tracking to prevent a newer dispatch
//! reading an in-flight older result (R07 risk).
//!
//! State machine per staging buffer:
//!   A = GPU computation in flight (buffer locked as OUTPUT)
//!   B = dispatch completed, data copied to CPU
//!   C = CPU consumed → returned to the executor's free list.
//!
//! In wgpu 30 (no more explicit Fence), `device.poll` drives the mapping. The
//! mapping stays live from `begin_map` until `recycle`: `get_data` hands out a
//! view over GPU memory, so the consumer copies straight into whatever it
//! keeps instead of through an intermediate CPU-side `Vec`.

use std::collections::VecDeque;
use std::sync::mpsc;
use std::time::Duration;

pub struct StagingChain {
    slots: Vec<StagingSlot>,
    free_queue: VecDeque<usize>,
    inflight_count: usize,
    ready_count: usize,
}

struct StagingSlot {
    buffer: wgpu::Buffer,
    phase: StagingPhase,
    /// Bytes covered by the live mapping. Non-zero while `ReadyForRead`, where
    /// `get_data` uses it to slice the mapped range; `recycle` unmaps and
    /// clears it.
    mapped_size: usize,
    /// Set by `begin_map`, cleared by `try_finish_map`. Holding the receiver
    /// here is what lets the mapping be polled from an event loop instead of
    /// blocking until the GPU is done.
    pending_map: Option<PendingMap>,
}

struct PendingMap {
    rx: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    size: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StagingPhase {
    Free,
    InFlight,
    ReadyForRead,
    Consumed,
}

impl StagingChain {
    pub fn new(device: &wgpu::Device, capacity: usize, max_buffer_size: usize) -> Self {
        let mut slots = Vec::with_capacity(capacity);
        let mut free_queue = VecDeque::with_capacity(capacity);
        for i in 0..capacity {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("c2me_wgpu_staging_{}", i)),
                size: max_buffer_size as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            slots.push(StagingSlot {
                buffer,
                phase: StagingPhase::Free,
                mapped_size: 0,
                pending_map: None,
            });
            free_queue.push_back(i);
        }
        Self {
            slots,
            free_queue,
            inflight_count: 0,
            ready_count: 0,
        }
    }

    /// 返回 (staging_buffer, slot_handle)
    pub fn acquire_slot(&mut self) -> Option<(wgpu::Buffer, SlotHandle)> {
        let idx = self.free_queue.pop_front()?;
        let slot = &mut self.slots[idx];
        debug_assert!(slot.phase == StagingPhase::Free || slot.phase == StagingPhase::Consumed);
        slot.phase = StagingPhase::InFlight;
        self.inflight_count += 1;
        let handle = SlotHandle { index: idx };
        Some((slot.buffer.clone(), handle))
    }

    /// Start an asynchronous map of `byte_count` bytes. Returns immediately;
    /// the mapping is driven by `try_finish_map`, which the caller polls.
    ///
    /// This is the pipelining half of the readback: the GPU keeps computing
    /// the next batch while this one is being mapped, instead of the executor
    /// thread sitting in `poll(Wait)` for the whole round trip.
    pub fn begin_map(&mut self, handle: SlotHandle, device: &wgpu::Device, byte_count: usize) {
        let slot = &mut self.slots[handle.index];
        debug_assert!(slot.phase == StagingPhase::InFlight,
            "begin_map on non-InFlight slot (phase = {:?})", slot.phase);
        let size = byte_count.min(slot.buffer.size() as usize);
        let slice = slot.buffer.slice(..size as u64);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        slot.pending_map = Some(PendingMap { rx, size });
        // Drive one poll so the callback is queued.
        let _ = device.poll(wgpu::PollType::Poll);
    }

    /// Non-blocking check for a completed mapping. Returns true once the
    /// mapping is live and the slot has moved to ReadyForRead.
    pub fn try_finish_map(&mut self, handle: SlotHandle, device: &wgpu::Device) -> bool {
        let idx = handle.index;
        if self.slots[idx].pending_map.is_none() {
            return false;
        }
        let _ = device.poll(wgpu::PollType::Poll);

        let size = {
            let pm = self.slots[idx].pending_map.as_ref().unwrap();
            match pm.rx.try_recv() {
                Ok(Ok(())) => pm.size,
                Ok(Err(e)) => panic!("map_async error: {:?}", e),
                Err(mpsc::TryRecvError::Empty) => return false,
                Err(mpsc::TryRecvError::Disconnected) => {
                    panic!("map_async channel disconnected");
                }
            }
        };

        let slot = &mut self.slots[idx];
        slot.pending_map = None;
        // Keep the mapping live: the consumer reads straight out of it in
        // `get_data`. `recycle` is what unmaps and ends the slot's read phase.
        slot.mapped_size = size;
        slot.phase = StagingPhase::ReadyForRead;
        self.inflight_count = self.inflight_count.saturating_sub(1);
        self.ready_count += 1;
        true
    }

    /// Drive the device once and finish any mapping that has completed.
    /// Returns the slots that became ready, so the caller can publish their
    /// results.
    ///
    /// The device poll happens here rather than on a timer because wgpu only
    /// resolves `map_async` callbacks when someone polls; Java's status
    /// polling is the heartbeat that makes this happen often enough.
    pub fn poll_pending(&mut self, device: &wgpu::Device) -> Vec<SlotHandle> {
        let _ = device.poll(wgpu::PollType::Poll);
        let mut done = Vec::new();
        for i in 0..self.slots.len() {
            if self.slots[i].pending_map.is_some() {
                let h = SlotHandle { index: i };
                if self.try_finish_map(h, device) {
                    done.push(h);
                }
            }
        }
        done
    }

    pub fn mark_ready(&mut self, handle: SlotHandle, device: &wgpu::Device, byte_count: usize) {
        let slot = &mut self.slots[handle.index];
        debug_assert!(slot.phase == StagingPhase::InFlight,
            "mark_ready called on non-InFlight slot (phase = {:?})", slot.phase);

        let size = byte_count.min(slot.buffer.size() as usize);
        let slice = slot.buffer.slice(..size as u64);

        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });

        loop {
            match rx.try_recv() {
                Ok(inner) => {
                    match inner {
                        Ok(()) => break,
                        Err(e) => panic!("map_async error: {:?}", e),
                    }
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    panic!("map_async channel disconnected");
                }
                _ => ()
            }

            let _ = device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(Duration::from_millis(50)),
            });
        }

        slot.mapped_size = size;
        slot.phase = StagingPhase::ReadyForRead;
        self.inflight_count = self.inflight_count.saturating_sub(1);
        self.ready_count += 1;
    }

    /// Borrow the mapped bytes of a ready slot.
    ///
    /// The view reads GPU-mapped memory directly, so the caller copies once
    /// into whatever it keeps (`decode_batch`). It must be dropped before
    /// [`Self::recycle`]: wgpu panics on unmapping a buffer that still has a
    /// live view.
    pub fn get_data(&self, handle: SlotHandle) -> Option<wgpu::BufferView> {
        let slot = &self.slots[handle.index];
        if slot.phase != StagingPhase::ReadyForRead {
            return None;
        }
        slot.buffer
            .slice(..slot.mapped_size as u64)
            .get_mapped_range()
            .ok()
    }

    /// Return a slot to the free list.
    ///
    /// Safe from any phase and idempotent, so error paths may call it without
    /// checking whether the mapping finished first:
    ///   * `InFlight` — a pending map is cancelled (`unmap` is what drops it;
    ///     the late callback then targets a closed channel and is ignored) and
    ///     the in-flight counter is decremented.
    ///   * `ReadyForRead` — the mapping is dropped; the consumer has already
    ///     copied what it needs.
    ///   * `Free` / `Consumed` — already in the free list; return without
    ///     queueing the index twice, which would hand one slot to two batches.
    pub fn recycle(&mut self, handle: SlotHandle) {
        let slot = &mut self.slots[handle.index];
        match slot.phase {
            StagingPhase::Free | StagingPhase::Consumed => return,
            StagingPhase::InFlight => {
                self.inflight_count = self.inflight_count.saturating_sub(1);
                slot.pending_map = None;
                // A pending map would make the buffer unmappable for the next
                // batch, so cancel it explicitly.
                slot.buffer.unmap();
            }
            StagingPhase::ReadyForRead => {
                self.ready_count = self.ready_count.saturating_sub(1);
                // The consumer's copy is out; release the mapping so the slot
                // can be written by the next batch.
                slot.buffer.unmap();
            }
        }
        slot.phase = StagingPhase::Consumed;
        slot.mapped_size = 0;
        self.free_queue.push_back(handle.index);
    }

    pub fn capacity(&self) -> usize { self.slots.len() }
    pub fn slot_size(&self) -> usize { self.slots.first().map_or(0, |s| s.buffer.size() as usize) }
    pub fn inflight_count(&self) -> usize { self.inflight_count }
    pub fn ready_count(&self) -> usize { self.ready_count }
    pub fn free_count(&self) -> usize {
        self.slots.len() - self.inflight_count - self.ready_count
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SlotHandle {
    index: usize,
}