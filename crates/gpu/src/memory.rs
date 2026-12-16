//! Heaps as buffers and bump arenas.

use super::*;
mod limits;
pub use limits::available_ram;

impl Gpu {
    fn memory_type(&self, heap: Heap) -> Result<u32> {
        let i = match heap {
            Heap::Device => 0,
            Heap::Bar => 1,
            Heap::Host => 2,
        };
        self.memory_types[i].ok_or(Error::NoMemoryType(heap))
    }

    /// Heap index (Vulkan numbering) behind one of our heaps.
    pub fn heap_index(&self, heap: Heap) -> Result<u32> {
        Ok(self.mem_props.memory_types[self.memory_type(heap)? as usize].heap_index)
    }

    /// Current budget and usage of the heap behind `heap`.
    pub fn budget(&self, heap: Heap) -> Result<HeapBudget> {
        let hi = self.heap_index(heap)? as usize;
        let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
        unsafe {
            self.instance
                .get_physical_device_memory_properties2(self.pdev, &mut p2)
        };
        let heaps = p2.memory_properties.memory_heaps;
        let size = heaps[hi].size;
        let mut budget = b.heap_budget[hi];
        // Without Resizable BAR radv reports the invisible VRAM and the 1 GiB host-visible window as two
        // heaps, but charges the other processes' whole VRAM use to the invisible one — also the part
        // that sits in the window (measured 2026-12-06: budget = size − 1,663 MiB with a desktop holding
        // 1,627–1,663 MiB of which 502 visible; the window's own budget was size − 503 MiB). Our
        // device-heap memory cannot be placed in the window, so that part is not competing for it: give
        // it back. Keeps [`DEVICE_KEEP`] and the whole of the others' invisible use.
        let shared = self.heap_index(Heap::Bar).ok() == self.heap_index(Heap::Device).ok();
        if heap == Heap::Device || (heap == Heap::Bar && shared) {
            if !shared && let Ok(bi) = self.heap_index(Heap::Bar) {
                let others_visible = heaps[bi as usize]
                    .size
                    .saturating_sub(b.heap_budget[bi as usize]);
                budget = budget.saturating_add(others_visible).min(size);
            }
            // RADV can keep reporting free space after allocations spill into GTT.
            // Cap both views of a shared heap by total unused physical VRAM.
            if let Some(free) = self.kernel_free(shared) {
                budget = budget.min(b.heap_usage[hi].saturating_add(free));
            }
        } else if heap == Heap::Host
            && let Some(free) = available_ram()
        {
            budget = budget.min(b.heap_usage[hi].saturating_add(free));
        }
        Ok(HeapBudget {
            size,
            budget,
            usage: b.heap_usage[hi],
        })
    }

    /// Unused VRAM outside the host-visible window, from the kernel's counters (`mem_info_vram_*`
    /// in sysfs); `None` if they cannot be read.
    pub fn vram_invisible_free(&self) -> Option<u64> {
        self.kernel_free(false)
    }

    fn kernel_free(&self, shared: bool) -> Option<u64> {
        let dir = self.sysfs.as_ref()?;
        let rd = |f: &str| -> Option<u64> {
            std::fs::read_to_string(dir.join(f))
                .ok()?
                .trim()
                .parse()
                .ok()
        };
        let total = rd("mem_info_vram_total")?;
        let used = rd("mem_info_vram_used")?;
        let visible = if shared {
            None
        } else {
            Some((
                rd("mem_info_vis_vram_total")?,
                rd("mem_info_vis_vram_used")?,
            ))
        };
        Some(limits::free(total, used, visible))
    }

    /// Fails with [`Error::OutOfBudget`] unless `need + reserve` bytes are free in `heap`.
    pub fn check_budget(&self, heap: Heap, need: u64, reserve: u64) -> Result<()> {
        let b = self.budget(heap)?;
        if need.saturating_add(reserve) > b.free() {
            return Err(Error::OutOfBudget {
                heap,
                need: need.saturating_add(reserve),
                free: b.free(),
            });
        }
        Ok(())
    }

    /// What this process holds in `heap` through [`Gpu::buffer`] (arenas and staging included):
    /// live bytes and buffers, and the high-water mark of the live bytes (TODO B9).
    pub fn held(&self, heap: Heap) -> Held {
        self.held.get()[heap as usize]
    }

    fn tally(&self, heap: Heap, bytes: u64, add: bool) {
        let mut h = self.held.get();
        let t = &mut h[heap as usize];
        if add {
            t.bytes += bytes;
            t.buffers += 1;
            t.peak = t.peak.max(t.bytes);
        } else {
            t.bytes -= bytes;
            t.buffers -= 1;
        }
        self.held.set(h);
    }

    // -- buffers ------------------------------------------------------------------------------

    /// One dedicated allocation holding one buffer. `size` must be < 4 GiB. A device-heap allocation
    /// that would leave less than [`DEVICE_KEEP`] of the heap's budget fails with
    /// [`Error::OutOfBudget`]: radv would grant it and amdgpu would evict buffers (ours or the
    /// compositor's) to GTT, which has hung the card twice (TODO 7.7, 2026-12-05).
    pub fn buffer(&self, heap: Heap, size: u64) -> Result<Buffer> {
        assert!(
            size > 0 && size <= ARENA_MAX,
            "buffer size {size} out of range"
        );
        if heap == Heap::Device
            || (heap == Heap::Bar && self.heap_index(heap)? == self.heap_index(Heap::Device)?)
        {
            self.check_budget(heap, size, DEVICE_KEEP)?;
        }
        unsafe {
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
            let mt = self.memory_type(heap)?;
            let buf = self
                .device
                .create_buffer(
                    &vk::BufferCreateInfo::default().size(size).usage(usage),
                    None,
                )
                .ctx("vkCreateBuffer")?;
            let req = self.device.get_buffer_memory_requirements(buf);
            assert!(req.memory_type_bits & (1 << mt) != 0);
            let mut flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mut prio = vk::MemoryPriorityAllocateInfoEXT::default().priority(1.0);
            let mut ai = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mt)
                .push_next(&mut flags);
            if self.priority && heap != Heap::Host {
                ai = ai.push_next(&mut prio);
            }
            let mem = match self.device.allocate_memory(&ai, None) {
                Ok(m) => m,
                Err(e) => {
                    self.device.destroy_buffer(buf, None);
                    return Err(vk_error("vkAllocateMemory", e));
                }
            };
            let mapped = self
                .device
                .bind_buffer_memory(buf, mem, 0)
                .ctx("vkBindBufferMemory")
                .and_then(|_| {
                    if heap.mapped() {
                        self.device
                            .map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                            .map(|p| p.cast::<u8>())
                            .ctx("vkMapMemory")
                    } else {
                        Ok(std::ptr::null_mut())
                    }
                });
            let ptr = match mapped {
                Ok(p) => p,
                Err(e) => {
                    self.device.destroy_buffer(buf, None);
                    self.device.free_memory(mem, None);
                    return Err(e);
                }
            };
            let addr = self
                .device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf));
            self.tally(heap, size, true);
            Ok(Buffer {
                buf,
                mem,
                size,
                addr,
                ptr,
                heap,
            })
        }
    }

    pub fn free(&self, b: Buffer) {
        self.tally(b.heap, b.size, false);
        unsafe {
            self.device.destroy_buffer(b.buf, None);
            self.device.free_memory(b.mem, None);
        }
    }

    /// An arena of `size` bytes (≤ 2 GiB) for sub-allocation.
    pub fn arena(&self, heap: Heap, size: u64) -> Result<Arena> {
        Ok(Arena {
            buffer: self.buffer(heap, size)?,
            used: 0,
        })
    }
}

/// Bytes one process holds in one heap ([`Gpu::held`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Held {
    pub bytes: u64,
    pub buffers: u64,
    /// Highest `bytes` since the device was opened.
    pub peak: u64,
}

/// Largest single allocation we make (the device limit is 0xfffffffc). 3 GiB covers
/// the full-path logits buffer up to ~5400 rows (vocab*4 B/row); beyond that the
/// engine refuses with a clear error instead of a dedicated-allocation panic.
pub const ARENA_MAX: u64 = 3 << 30;
/// Device-heap budget that [`Gpu::buffer`] leaves free: room for the desktop to grow while we run.
pub const DEVICE_KEEP: u64 = 256 << 20;
/// Alignment of every sub-allocation.
pub const ALIGN: u64 = 256;

/// A buffer with its own memory. Must be released with [`Gpu::free`] (no RAII: the engine owns
/// all GPU objects for the whole process lifetime).
pub struct Buffer {
    pub buf: vk::Buffer,
    pub(crate) mem: vk::DeviceMemory,
    pub size: u64,
    /// Device address of byte 0.
    pub addr: u64,
    pub(crate) ptr: *mut u8,
    pub heap: Heap,
}

impl Buffer {
    /// Panics unless the `size` bytes at `offset` lie inside the buffer; `what` names the operation.
    /// Every transfer is checked when it is recorded: an offset taken from the wrong base (an address
    /// that was never one, `addr - buffer.addr` wrapped) would otherwise be a page fault on the card.
    #[track_caller]
    pub fn check(&self, what: &str, offset: u64, size: u64) {
        assert!(
            offset.checked_add(size).is_some_and(|end| end <= self.size),
            "{what} out of bounds: {size} B at offset {offset:#x} of a buffer of {} B",
            self.size
        );
    }
    /// [`Buffer::check`] for a device address that a kernel will be given (push constants are not
    /// checked anywhere else): the `size` bytes at `addr` must lie inside the buffer.
    #[track_caller]
    pub fn check_addr(&self, what: &str, addr: u64, size: u64) {
        self.check(what, addr.wrapping_sub(self.addr), size);
    }
    /// Host pointer of a mapped buffer (BAR or host heap).
    pub fn mapped(&self) -> Option<*mut u8> {
        (!self.ptr.is_null()).then_some(self.ptr)
    }
    /// Mapped bytes (BAR or host heap only).
    ///
    /// # Safety
    /// The GPU must not be writing this buffer concurrently.
    pub unsafe fn bytes_mut(&mut self) -> &mut [u8] {
        assert!(!self.ptr.is_null(), "buffer is not mapped");
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.size as usize) }
    }
}

/// A region inside an arena.
#[derive(Clone, Copy, Debug)]
pub struct Slice {
    pub buf: vk::Buffer,
    pub offset: u64,
    pub size: u64,
    pub addr: u64,
}

/// Bump allocator over one [`Buffer`].
pub struct Arena {
    pub buffer: Buffer,
    pub used: u64,
}

impl Arena {
    pub fn alloc(&mut self, size: u64) -> Result<Slice> {
        let off = self.used.next_multiple_of(ALIGN);
        if off + size > self.buffer.size {
            return Err(Error::ArenaFull {
                need: size,
                left: self.buffer.size.saturating_sub(off),
            });
        }
        self.used = off + size;
        Ok(Slice {
            buf: self.buffer.buf,
            offset: off,
            size,
            addr: self.buffer.addr + off,
        })
    }
    pub fn left(&self) -> u64 {
        self.buffer
            .size
            .saturating_sub(self.used.next_multiple_of(ALIGN))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A buffer of `size` bytes that only [`Buffer::check`] may look at (no device behind it).
    fn buffer(size: u64) -> Buffer {
        Buffer {
            buf: vk::Buffer::null(),
            mem: vk::DeviceMemory::null(),
            size,
            addr: 0x8000_4000_0000,
            ptr: std::ptr::null_mut(),
            heap: Heap::Device,
        }
    }

    #[test]
    fn check_takes_ranges_inside() {
        let b = buffer(4096);
        b.check("fill", 0, 4096);
        b.check("fill", 4092, 4);
        b.check("copy source", 4096, 0);
    }

    #[test]
    #[should_panic(expected = "fill out of bounds: 8 B at offset 0xffc of a buffer of 4096 B")]
    fn check_refuses_the_end() {
        buffer(4096).check("fill", 4092, 8);
    }

    /// 2026-12-11: an offset that was never made an address, minus the buffer's address, in a release
    /// build (no overflow check) — as an offset it is far outside, and offset + size may wrap back inside.
    #[test]
    #[should_panic(expected = "out of bounds")]
    fn check_refuses_a_wrapped_offset() {
        let b = buffer(1 << 30);
        b.check("fill", 0x1638_2000u64.wrapping_sub(b.addr), 65536);
    }

    /// A kernel address below the buffer (an offset that was never made an address) is refused.
    #[test]
    #[should_panic(expected = "stage map out of bounds")]
    fn check_addr_refuses_an_offset() {
        buffer(1 << 30).check_addr("stage map", 0x1638_2000, 65536);
    }

    #[test]
    fn check_addr_takes_addresses_inside() {
        let b = buffer(1 << 20);
        b.check_addr("stage", b.addr + 4096, 8192);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn check_refuses_a_sum_that_wraps() {
        buffer(4096).check("copy destination", u64::MAX - 15, 32);
    }
}
