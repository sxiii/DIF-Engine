/// A separate BAR competes only for the visible window. With ReBAR the
/// whole VRAM pool is visible, so subtracting that window would yield zero.
pub(super) fn free(total: u64, used: u64, visible: Option<(u64, u64)>) -> u64 {
    let (window, in_window) = visible.unwrap_or_default();
    total
        .saturating_sub(window)
        .saturating_sub(used.saturating_sub(in_window))
        .min(total.saturating_sub(used))
}

fn available(text: &str) -> Option<u64> {
    let mut fields = text
        .lines()
        .find_map(|l| l.strip_prefix("MemAvailable:"))?
        .split_whitespace();
    let kb = fields.next()?.parse::<u64>().ok()?;
    (fields.next()? == "kB").then_some(())?;
    kb.checked_mul(1024)
}

/// Linux's estimate, including reclaimable cache. Other systems retain their driver limits.
pub fn available_ram() -> Option<u64> {
    available(&std::fs::read_to_string("/proc/meminfo").ok()?)
}

#[test]
fn shared_and_split_vram() {
    assert_eq!(free(24, 7, None), 17);
    assert_eq!(free(24, 7, Some((4, 2))), 15);
    assert_eq!(free(24, 30, None), 0);
    assert_eq!(free(24, 7, Some((30, 10))), 0);
    assert_eq!(
        available("MemTotal: 98 kB\nMemAvailable: 45 kB"),
        Some(45 * 1024)
    );
    assert_eq!(available("MemFree: 1 kB"), None);
    assert_eq!(available("MemAvailable: 10 MB"), None);
}
