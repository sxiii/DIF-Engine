//! Kernels and the command recorder.

use super::*;

#[derive(Clone)]
pub struct Kernel {
    pub(crate) pipeline: vk::Pipeline,
    pub name: &'static str,
}

/// Push-constant argument structs must be plain data: `#[repr(C)]`, only `u32`/`f32`/`u64` fields,
/// laid out exactly like the shader's `scalar` push-constant block.
///
/// # Safety
/// The type must have no padding bytes and no pointers/references.
pub unsafe trait Args: Copy {}
unsafe impl Args for [u32; 1] {}
unsafe impl Args for [u32; 2] {}
unsafe impl Args for [u32; 4] {}

pub struct Recorder<'g> {
    pub(crate) gpu: &'g Gpu,
    pub(crate) cb: vk::CommandBuffer,
    pub(crate) labels: Vec<&'static str>,
    /// per label: barriers recorded up to that operation (TODO K1)
    pub(crate) marks: Vec<usize>,
    pub(crate) timed: bool,
    pub(crate) bound: vk::Pipeline,
    pub(crate) n_dispatch: usize,
    pub(crate) n_barrier: usize,
    pub(crate) span: bool,
}

impl<'g> Recorder<'g> {
    /// The device this recorder belongs to (e.g. to create pipelines on first use).
    pub fn gpu(&self) -> &'g Gpu {
        self.gpu
    }

    /// Timestamp 0 (start of the recording).
    pub(crate) fn stamp(&mut self) {
        unsafe {
            self.gpu.device.cmd_write_timestamp2(
                self.cb,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                self.gpu.query_pool,
                0,
            )
        };
    }

    fn after(&mut self, label: &'static str) {
        if self.timed {
            self.labels.push(label);
            self.marks.push(self.n_barrier);
            let i = self.labels.len() as u32;
            assert!(i < QUERY_COUNT, "too many timestamps in one recording");
            unsafe {
                self.gpu.device.cmd_write_timestamp2(
                    self.cb,
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    self.gpu.query_pool,
                    i,
                )
            };
        }
    }

    /// Gives the operation recorded last another label in the timings (a role of a shared kernel).
    /// The recorded commands are unchanged.
    pub fn relabel(&mut self, label: &'static str) {
        if self.timed
            && let Some(l) = self.labels.last_mut()
        {
            *l = label;
        }
    }

    /// Dispatches recorded so far.
    pub fn dispatches(&self) -> usize {
        self.n_dispatch
    }

    /// Records one dispatch of `k` with `groups` workgroups and `args` as push constants.
    pub fn dispatch<A: Args>(&mut self, k: &Kernel, groups: [u32; 3], args: &A) {
        let size = size_of::<A>();
        assert!(
            size <= MAX_PUSH && size.is_multiple_of(4),
            "push constants of {} must be ≤ 256 B, multiple of 4",
            k.name
        );
        let bytes = unsafe { std::slice::from_raw_parts(args as *const A as *const u8, size) };
        unsafe {
            let d = &self.gpu.device;
            if self.bound != k.pipeline {
                d.cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::COMPUTE, k.pipeline);
                self.bound = k.pipeline;
            }
            d.cmd_push_constants(
                self.cb,
                self.gpu.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytes,
            );
            d.cmd_dispatch(self.cb, groups[0], groups[1], groups[2]);
        }
        self.n_dispatch += 1;
        self.after(k.name);
    }

    /// Execution + memory dependency: everything before (compute or transfer) is finished and
    /// visible to everything after.
    pub fn barrier(&mut self) {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        self.n_barrier += 1;
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(S::COMPUTE_SHADER | S::TRANSFER)
            .src_access_mask(A::SHADER_STORAGE_WRITE | A::TRANSFER_WRITE)
            .dst_stage_mask(S::COMPUTE_SHADER | S::TRANSFER)
            .dst_access_mask(
                A::SHADER_STORAGE_READ
                    | A::SHADER_STORAGE_WRITE
                    | A::TRANSFER_READ
                    | A::TRANSFER_WRITE,
            )];
        unsafe {
            self.gpu
                .device
                .cmd_pipeline_barrier2(self.cb, &vk::DependencyInfo::default().memory_barriers(&mb))
        };
    }

    /// Makes device writes visible to the host (before reading a mapped buffer after the run).
    pub fn barrier_host(&mut self) {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(S::COMPUTE_SHADER | S::TRANSFER)
            .src_access_mask(A::SHADER_STORAGE_WRITE | A::TRANSFER_WRITE)
            .dst_stage_mask(S::HOST)
            .dst_access_mask(A::HOST_READ)];
        unsafe {
            self.gpu
                .device
                .cmd_pipeline_barrier2(self.cb, &vk::DependencyInfo::default().memory_barriers(&mb))
        };
    }

    /// Copies `size` bytes; both ranges must lie inside their buffers ([`Buffer::check`]).
    #[track_caller]
    pub fn copy(&mut self, src: &Buffer, src_off: u64, dst: &Buffer, dst_off: u64, size: u64) {
        src.check("copy source", src_off, size);
        dst.check("copy destination", dst_off, size);
        let region = vk::BufferCopy {
            src_offset: src_off,
            dst_offset: dst_off,
            size,
        };
        unsafe {
            self.gpu
                .device
                .cmd_copy_buffer(self.cb, src.buf, dst.buf, &[region])
        };
        self.after("copy");
    }

    /// Fills `size` bytes (multiple of 4) at `offset` with the 32-bit pattern `value`; the range must
    /// lie inside the buffer ([`Buffer::check`]).
    #[track_caller]
    pub fn fill(&mut self, dst: &Buffer, offset: u64, size: u64, value: u32) {
        dst.check("fill", offset, size);
        unsafe {
            self.gpu
                .device
                .cmd_fill_buffer(self.cb, dst.buf, offset, size, value)
        };
        self.after("fill");
    }

    pub fn finish(mut self) -> Result<Commands<'g>> {
        if self.span {
            self.timed = true;
            self.after("span");
        }
        unsafe {
            self.gpu
                .device
                .end_command_buffer(self.cb)
                .ctx("vkEndCommandBuffer")?
        };
        Ok(Commands {
            gpu: self.gpu,
            cb: self.cb,
            labels: self.labels,
            marks: self.marks,
            timed: self.timed,
            n_dispatch: self.n_dispatch,
            n_barrier: self.n_barrier,
        })
    }
}

/// A finished command buffer; can be submitted any number of times with [`Gpu::run`].
pub struct Commands<'g> {
    pub(crate) gpu: &'g Gpu,
    pub(crate) cb: vk::CommandBuffer,
    pub(crate) labels: Vec<&'static str>,
    pub(crate) marks: Vec<usize>,
    pub(crate) timed: bool,
    pub(crate) n_dispatch: usize,
    pub(crate) n_barrier: usize,
}

impl Commands<'_> {
    /// Kernel dispatches recorded (timed or not).
    pub fn dispatches(&self) -> usize {
        self.n_dispatch
    }
    /// Compute barriers recorded ([`Recorder::barrier`]).
    pub fn barriers(&self) -> usize {
        self.n_barrier
    }
}

impl Drop for Commands<'_> {
    fn drop(&mut self) {
        unsafe {
            self.gpu
                .device
                .free_command_buffers(self.gpu.cmd_pool, &[self.cb])
        };
    }
}

/// GPU time per recorded operation (time since the previous timestamp, so barrier waits are
/// charged to the following operation).
#[derive(Debug, Clone)]
pub struct Timings {
    pub total_us: f64,
    pub each: Vec<(&'static str, f64)>,
    /// Per entry of `each`: compute barriers recorded since the entry before it.
    pub barriers: Vec<usize>,
}

impl Timings {
    /// Sum and count per label, sorted by total time, largest first.
    pub fn by_label(&self) -> Vec<(&'static str, f64, usize)> {
        let mut m: Vec<(&'static str, f64, usize)> = Vec::new();
        for &(l, t) in &self.each {
            match m.iter_mut().find(|e| e.0 == l) {
                Some(e) => {
                    e.1 += t;
                    e.2 += 1;
                }
                None => m.push((l, t, 1)),
            }
        }
        m.sort_by(|a, b| b.1.total_cmp(&a.1));
        m
    }
}
