//! Print the VRAM budget components the engine's precheck sees, without allocating.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = gpu::Gpu::new()?;
    println!("gpu: {}", gpu.name);
    let b = gpu.budget(gpu::Heap::Device)?;
    let gib = 1i64 << 30;
    println!("heap size    : {:.2} GiB", b.size as f64 / gib as f64);
    println!("radv budget  : {:.2} GiB", b.budget as f64 / gib as f64);
    println!("process usage: {:.2} GiB", b.usage as f64 / gib as f64);
    println!("free         : {:.2} GiB", b.free() as f64 / gib as f64);
    match gpu.vram_invisible_free() {
        Some(f) => println!("kernel invisible free: {:.2} GiB", f as f64 / gib as f64),
        None => println!("kernel invisible free: UNAVAILABLE (sysfs read failed)"),
    }
    Ok(())
}
