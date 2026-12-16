//! Kernel creation, recording, running and host transfers on [`Gpu`].

use super::*;

impl Gpu {
    /// Creates a compute pipeline. `subgroup` is 32 or 64 (wave size, required and full);
    /// `spec` sets specialization constants 0, 1, … in order.
    pub fn kernel(
        &self,
        name: &'static str,
        spv: &[u8],
        subgroup: u32,
        spec: &[u32],
    ) -> Result<Kernel> {
        unsafe {
            let code = ash::util::read_spv(&mut std::io::Cursor::new(spv))
                .map_err(|e| Error::Shader(e.to_string()))?;
            let module = self
                .device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)
                .ctx("vkCreateShaderModule")?;
            let entries: Vec<vk::SpecializationMapEntry> = (0..spec.len())
                .map(|i| vk::SpecializationMapEntry {
                    constant_id: i as u32,
                    offset: 4 * i as u32,
                    size: 4,
                })
                .collect();
            let data: Vec<u8> = spec.iter().flat_map(|v| v.to_le_bytes()).collect();
            let si = vk::SpecializationInfo::default()
                .map_entries(&entries)
                .data(&data);
            let mut rss = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(subgroup);
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main")
                .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
                .specialization_info(&si)
                .push_next(&mut rss);
            let ci = [vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(self.layout)];
            let r = self
                .device
                .create_compute_pipelines(vk::PipelineCache::null(), &ci, None);
            self.device.destroy_shader_module(module, None);
            let pipeline = r.map_err(|(_, e)| vk_error("vkCreateComputePipelines", e))?[0];
            Ok(Kernel { pipeline, name })
        }
    }

    pub fn destroy_kernel(&self, k: Kernel) {
        unsafe { self.device.destroy_pipeline(k.pipeline, None) }
    }

    // -- commands -----------------------------------------------------------------------------

    /// Starts recording a command buffer. With `timed`, a timestamp is written at the start and
    /// after every dispatch / copy (at most 8191 per recording).
    /// Like [`Gpu::record`] with timestamps only at the start and the end: the GPU time of the whole
    /// recording without the serialising effect of a timestamp after every dispatch.
    pub fn record_span(&self) -> Result<Recorder<'_>> {
        let mut r = self.record(false)?;
        unsafe {
            self.device
                .cmd_reset_query_pool(r.cb, self.query_pool, 0, QUERY_COUNT);
        }
        r.stamp();
        r.span = true;
        Ok(r)
    }

    pub fn record(&self, timed: bool) -> Result<Recorder<'_>> {
        unsafe {
            let cb = self
                .device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.cmd_pool)
                        .command_buffer_count(1),
                )
                .ctx("vkAllocateCommandBuffers")?[0];
            self.device
                .begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())
                .ctx("vkBeginCommandBuffer")?;
            let mut r = Recorder {
                gpu: self,
                cb,
                labels: Vec::new(),
                timed,
                bound: vk::Pipeline::null(),
                n_dispatch: 0,
                n_barrier: 0,
                marks: Vec::new(),
                span: false,
            };
            if timed {
                self.device
                    .cmd_reset_query_pool(cb, self.query_pool, 0, QUERY_COUNT);
                r.stamp();
            }
            Ok(r)
        }
    }

    /// Submits a finished recording and waits for it. Returns per-label GPU times if timed.
    ///
    /// Fails with [`Error::DeviceLost`], without submitting, once the card is lost to this process
    /// ([`lost`]); and after the run if anything of this process has page-faulted on the card, which a
    /// completed fence does not tell.
    pub fn run(&self, c: &Commands<'_>) -> Result<Option<Timings>> {
        check_lost()?;
        let t0 = std::time::Instant::now();
        let mut t_wait = t0;
        let mut waited = std::time::Duration::ZERO;
        unsafe {
            let fence = self
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .ctx("vkCreateFence")?;
            let cbs = [c.cb];
            let r = self
                .device
                .queue_submit(
                    self.queue,
                    &[vk::SubmitInfo::default().command_buffers(&cbs)],
                    fence,
                )
                .ctx("vkQueueSubmit");
            let w = r.and_then(|_| {
                t_wait = std::time::Instant::now();
                // Polling can exhaust a fractional CPU quota before the next submission.
                // Compile just one wait policy so the normal path has no runtime switch.
                #[cfg(feature = "blocking-wait")]
                let w = self
                    .device
                    .wait_for_fences(&[fence], true, u64::MAX)
                    .ctx("vkWaitForFences");
                #[cfg(not(feature = "blocking-wait"))]
                let w = loop {
                    match self.device.get_fence_status(fence) {
                        Ok(true) => break Ok(()),
                        Ok(false) => std::hint::spin_loop(),
                        Err(e) => break Err(vk_error("vkGetFenceStatus", e)),
                    }
                };
                waited = t_wait.elapsed();
                w
            });
            self.device.destroy_fence(fence, None);
            let mut k = self.clock.get();
            k.runs += 1;
            k.wait_s += waited.as_secs_f64();
            k.submit_s += (t0.elapsed() - waited).as_secs_f64();
            self.clock.set(k);
            if let Err(e) = w {
                // A failed run is still diagnosable: radv answers vkGetDeviceFaultInfoEXT
                // with the process's last GPU fault even after the device is lost, and that
                // is exactly when we need the faulting address. Ask before returning, so a
                // page fault behind a DeviceLost is named instead of guessed at.
                if let Err(fe) = self.check_fault() {
                    return Err(Error::DeviceLost(format!("{e} | {fe}")));
                }
                return Err(e);
            }
        }
        self.check_fault()?;
        if !c.timed {
            return Ok(None);
        }
        let n = c.labels.len() + 1;
        let mut ts = vec![0u64; n];
        let t_stamps = std::time::Instant::now();
        unsafe {
            self.device
                .get_query_pool_results(
                    self.query_pool,
                    0,
                    &mut ts,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
                .ctx("vkGetQueryPoolResults")?;
        }
        let mut k = self.clock.get();
        k.stamps_s += t_stamps.elapsed().as_secs_f64();
        self.clock.set(k);
        let us = |a: u64, b: u64| b.wrapping_sub(a) as f64 * self.ts_period_ns / 1000.0;
        Ok(Some(Timings {
            total_us: us(ts[0], ts[n - 1]),
            each: c
                .labels
                .iter()
                .enumerate()
                .map(|(i, l)| (*l, us(ts[i], ts[i + 1])))
                .collect(),
            barriers: (0..c.marks.len())
                .map(|i| c.marks[i] - if i > 0 { c.marks[i - 1] } else { 0 })
                .collect(),
        }))
    }

    /// Host time of all runs so far (see [`HostClock`]).
    pub fn clock(&self) -> HostClock {
        self.clock.get()
    }

    /// Records, runs and frees a one-off command buffer.
    pub fn once(&self, f: impl FnOnce(&mut Recorder<'_>)) -> Result<()> {
        let mut r = self.record(false)?;
        f(&mut r);
        let c = r.finish()?;
        self.run(&c)?;
        Ok(())
    }

    /// Copies `data` into `dst` at `offset` through host staging (any heap, ≤ 4 GiB per call).
    pub fn upload(&self, st: &mut Staging, dst: &Buffer, offset: u64, data: &[u8]) -> Result<()> {
        st.upload(self, dst, offset, data)
    }

    /// Reads `out.len()` bytes from `src` at `offset`.
    #[track_caller]
    pub fn download(&self, src: &Buffer, offset: u64, out: &mut [u8]) -> Result<()> {
        src.check("download", offset, out.len() as u64);
        if src.heap.mapped() {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.ptr.add(offset as usize),
                    out.as_mut_ptr(),
                    out.len(),
                )
            };
            return Ok(());
        }
        let st = self.buffer(Heap::Host, out.len() as u64)?;
        let r = self.once(|r| r.copy(src, offset, &st, 0, out.len() as u64));
        if r.is_ok() {
            unsafe { std::ptr::copy_nonoverlapping(st.ptr, out.as_mut_ptr(), out.len()) };
        }
        self.free(st);
        r
    }
}
