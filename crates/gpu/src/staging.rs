//! Double-buffered host staging for uploads.

use super::*;

/// Double-buffered host staging for uploads: chunk n+1 is copied by the CPU while chunk n is
/// transferred by the GPU.
pub struct Staging {
    bufs: [Buffer; 2],
    cbs: [vk::CommandBuffer; 2],
    fences: [vk::Fence; 2],
    busy: [bool; 2],
    next: usize,
    pub chunk: u64,
}

impl Staging {
    pub fn new(gpu: &Gpu, chunk: u64) -> Result<Staging> {
        unsafe {
            let cbs = gpu
                .device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(gpu.cmd_pool)
                        .command_buffer_count(2),
                )
                .ctx("vkAllocateCommandBuffers")?;
            let f = || {
                gpu.device
                    .create_fence(&vk::FenceCreateInfo::default(), None)
                    .ctx("vkCreateFence")
            };
            Ok(Staging {
                bufs: [
                    gpu.buffer(Heap::Host, chunk)?,
                    gpu.buffer(Heap::Host, chunk)?,
                ],
                cbs: [cbs[0], cbs[1]],
                fences: [f()?, f()?],
                busy: [false; 2],
                next: 0,
                chunk,
            })
        }
    }

    fn wait(&mut self, gpu: &Gpu, i: usize) -> Result<()> {
        if self.busy[i] {
            unsafe {
                gpu.device
                    .wait_for_fences(&[self.fences[i]], true, u64::MAX)
                    .ctx("vkWaitForFences")?;
                gpu.device
                    .reset_fences(&[self.fences[i]])
                    .ctx("vkResetFences")?;
            }
            self.busy[i] = false;
        }
        Ok(())
    }

    /// Queues the copy of `data` to `dst[offset..]`. Data is fully read before return; the GPU
    /// side may still be in flight until [`Staging::flush`].
    pub fn upload(&mut self, gpu: &Gpu, dst: &Buffer, offset: u64, data: &[u8]) -> Result<()> {
        self.upload_with(gpu, dst, offset, data.len() as u64, |at, out| {
            out.copy_from_slice(&data[at as usize..at as usize + out.len()]);
            Ok(())
        })
    }

    /// [`Staging::upload`] of `len` bytes that `fill(at, out)` produces: it writes bytes
    /// `[at, at + out.len())` of the data into `out`, which is the staging buffer itself (or the
    /// destination, when that is mapped). Lets a file be read straight into staging.
    pub fn upload_with(
        &mut self,
        gpu: &Gpu,
        dst: &Buffer,
        offset: u64,
        len: u64,
        mut fill: impl FnMut(u64, &mut [u8]) -> Result<()>,
    ) -> Result<()> {
        dst.check("upload", offset, len);
        check_lost()?;
        let mut at = 0;
        while at < len {
            let n = (len - at).min(self.chunk);
            if let Some(p) = dst.mapped() {
                // SAFETY: `[offset + at, offset + at + n)` lies inside the mapped buffer (assert above).
                let out = unsafe {
                    std::slice::from_raw_parts_mut(p.add((offset + at) as usize), n as usize)
                };
                fill(at, out)?;
                at += n;
                continue;
            }
            let i = self.next;
            self.next ^= 1;
            self.wait(gpu, i)?;
            // SAFETY: staging buffer `i` is `chunk` bytes of mapped host memory and idle after `wait`.
            let out = unsafe { std::slice::from_raw_parts_mut(self.bufs[i].ptr, n as usize) };
            fill(at, out)?;
            unsafe {
                let cb = self.cbs[i];
                gpu.device
                    .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                    .ctx("vkResetCommandBuffer")?;
                gpu.device
                    .begin_command_buffer(
                        cb,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .ctx("vkBeginCommandBuffer")?;
                let region = vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: offset + at,
                    size: n,
                };
                gpu.device
                    .cmd_copy_buffer(cb, self.bufs[i].buf, dst.buf, &[region]);
                gpu.device
                    .end_command_buffer(cb)
                    .ctx("vkEndCommandBuffer")?;
                let cbs = [cb];
                gpu.device
                    .queue_submit(
                        gpu.queue,
                        &[vk::SubmitInfo::default().command_buffers(&cbs)],
                        self.fences[i],
                    )
                    .ctx("vkQueueSubmit")?;
            }
            self.busy[i] = true;
            at += n;
        }
        Ok(())
    }

    /// Waits until every queued copy has landed. Fails with [`Error::DeviceLost`] if the process has
    /// page-faulted on the card ([`lost`]).
    pub fn flush(&mut self, gpu: &Gpu) -> Result<()> {
        self.wait(gpu, 0)?;
        self.wait(gpu, 1)?;
        gpu.check_fault()
    }

    pub fn destroy(mut self, gpu: &Gpu) {
        let _ = self.flush(gpu);
        unsafe {
            gpu.device.free_command_buffers(gpu.cmd_pool, &self.cbs);
            for f in self.fences {
                gpu.device.destroy_fence(f, None);
            }
        }
        let [a, b] = self.bufs;
        gpu.free(a);
        gpu.free(b);
    }
}
