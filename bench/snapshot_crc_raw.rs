//! 用 rustc --edition=2024 -O 编译。传 --verify 输出各偏移和长度的校验值。

#[path = "../crates/panelbt-core/src/codec.rs"]
#[allow(dead_code)]
mod codec;

use std::hint::black_box;
use std::time::Instant;

fn main() {
    let data: Vec<u8> = (0u32..(1 << 24) + 64)
        .map(|i| ((i * 131) ^ (i >> 3) ^ (i >> 10)) as u8)
        .collect();
    if std::env::args().nth(1).as_deref() == Some("--verify") {
        for offset in 0..32 {
            for n in (0..512)
                .chain(4050..4128)
                .chain(65472..65568)
                .chain([1048575, 1048576, 1048577, 16777217])
            {
                println!("{offset} {n} {}", codec::crc32(&data[offset..offset + n]));
            }
        }
        return;
    }
    for n in [
        0, 1, 3, 4, 7, 8, 16, 30, 31, 32, 33, 48, 63, 64, 65, 96, 128, 255, 511, 1251, 5940, 65537,
        1048575, 16777217,
    ] {
        let loops = (1048576 / (n + 1)).clamp(1, 131072);
        let input = &data[3..3 + n];
        let mut timings = Vec::new();
        for _ in 0..9 {
            let t = Instant::now();
            for _ in 0..loops {
                black_box(codec::crc32(black_box(input)));
            }
            timings.push(t.elapsed().as_nanos() as f64 / loops as f64);
        }
        timings.sort_by(f64::total_cmp);
        println!("{n} {} {}", timings[4], codec::crc32(input));
    }
}
