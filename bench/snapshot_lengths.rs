//! 快照向量长度预检。以 rustc --edition=2024 -O 单独编译运行。

#[allow(dead_code)]
#[path = "../crates/panelbt-core/src/codec.rs"]
mod codec;

use codec::Codec;
use std::hint::black_box;
use std::time::Instant;

fn observe<T: Codec>(name: &str, values: Vec<T>, short: bool) {
    let count = values.len();
    let mut bytes = Vec::new();
    values.put(&mut bytes);
    if short {
        bytes.truncate(8 + count);
    }
    let mut rest = bytes.as_slice();
    let result = Vec::<T>::take(&mut rest);
    if short {
        assert_eq!(result.err().as_deref(), Some("snapshot: truncated"));
    } else {
        let mut out = Vec::new();
        result.unwrap().put(&mut out);
        assert_eq!(bytes, out);
        assert!(rest.is_empty());
    }

    let loops = if count < 100 { 8192 } else { 16 };
    let mut samples = Vec::new();
    for _ in 0..11 {
        let t = Instant::now();
        for _ in 0..loops {
            let mut r = black_box(bytes.as_slice());
            let _ = black_box(Vec::<T>::take(&mut r));
        }
        samples.push(t.elapsed().as_nanos() as f64 / loops as f64);
    }
    samples.sort_unstable_by(f64::total_cmp);
    println!(
        r#"{{"name":"{name}","count":{count},"bytes":{},"payload_read":{},"ns":{},"crc32":{}}}"#,
        bytes.len(),
        bytes.len() - rest.len() - 8,
        samples[samples.len() / 2],
        codec::crc32(&bytes)
    );
}

fn main() {
    let trade = (
        1usize,
        0usize,
        -0.0,
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
        f64::from_bits(0x7ff8_0000_0000_0031),
    );
    let n = 65536;
    observe("small", vec![trade; 16], false);
    observe("trades", vec![trade; n], false);
    observe("truncated_trades", vec![trade; n], true);
    observe("prices", vec![1.0f64; n], false);
    observe("truncated_prices", vec![1.0f64; n], true);
    observe("pending", vec![(0usize, 1.5); n], false);
    observe("truncated_pending", vec![(0usize, 1.5); n], true);
    observe("flags", vec![1u8; n], false);
}
