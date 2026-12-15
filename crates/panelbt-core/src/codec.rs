//! Minimal little-endian binary encoding for simulator snapshots.
//!
//! The format is private to this crate version: snapshots carry a magic
//! string and a format number and are rejected on mismatch.

pub trait Codec: Sized {
    /// Lower bound for one encoded element, independent of Rust padding.
    const MIN_BYTES: usize = 1;

    fn put(&self, w: &mut Vec<u8>);
    fn take(r: &mut &[u8]) -> Result<Self, String>;
}

fn bytes<const K: usize>(r: &mut &[u8]) -> Result<[u8; K], String> {
    if r.len() < K {
        return Err("snapshot: truncated".into());
    }
    let (head, tail) = r.split_at(K);
    *r = tail;
    Ok(head.try_into().unwrap())
}

impl Codec for u64 {
    const MIN_BYTES: usize = 8;

    fn put(&self, w: &mut Vec<u8>) {
        w.extend_from_slice(&self.to_le_bytes());
    }
    fn take(r: &mut &[u8]) -> Result<Self, String> {
        Ok(u64::from_le_bytes(bytes::<8>(r)?))
    }
}
impl Codec for i64 {
    const MIN_BYTES: usize = 8;

    fn put(&self, w: &mut Vec<u8>) {
        w.extend_from_slice(&self.to_le_bytes());
    }
    fn take(r: &mut &[u8]) -> Result<Self, String> {
        Ok(i64::from_le_bytes(bytes::<8>(r)?))
    }
}
impl Codec for f64 {
    const MIN_BYTES: usize = 8;

    fn put(&self, w: &mut Vec<u8>) {
        w.extend_from_slice(&self.to_bits().to_le_bytes());
    }
    fn take(r: &mut &[u8]) -> Result<Self, String> {
        Ok(f64::from_bits(u64::from_le_bytes(bytes::<8>(r)?)))
    }
}
impl Codec for usize {
    const MIN_BYTES: usize = 8;

    fn put(&self, w: &mut Vec<u8>) {
        (*self as u64).put(w)
    }
    fn take(r: &mut &[u8]) -> Result<Self, String> {
        usize::try_from(u64::take(r)?).map_err(|_| "snapshot: index overflow".into())
    }
}
impl Codec for bool {
    fn put(&self, w: &mut Vec<u8>) {
        w.push(u8::from(*self));
    }
    fn take(r: &mut &[u8]) -> Result<Self, String> {
        match bytes::<1>(r)?[0] {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err("snapshot: invalid boolean".into()),
        }
    }
}
impl Codec for u8 {
    fn put(&self, w: &mut Vec<u8>) {
        w.push(*self);
    }
    fn take(r: &mut &[u8]) -> Result<Self, String> {
        Ok(bytes::<1>(r)?[0])
    }
}
pub fn put_slice<T: Codec>(s: &[T], w: &mut Vec<u8>) {
    s.len().put(w);
    for x in s {
        x.put(w);
    }
}

pub fn put_option_slice<T: Codec>(s: Option<&[T]>, w: &mut Vec<u8>) {
    s.is_some().put(w);
    if let Some(slice) = s {
        put_slice(slice, w);
    }
}

impl<T: Codec> Codec for Vec<T> {
    const MIN_BYTES: usize = 8;

    fn put(&self, w: &mut Vec<u8>) {
        put_slice(self, w);
    }
    fn take(r: &mut &[u8]) -> Result<Self, String> {
        let k = usize::take(r)?;
        // Bound the reservation by the wire format before decoding any rows.
        // Dividing the remaining size avoids overflowing count * element size.
        if k > r.len() / T::MIN_BYTES.max(1) {
            return Err("snapshot: truncated".into());
        }
        let mut out = Vec::new();
        out.try_reserve_exact(k)
            .map_err(|_| "snapshot: cannot allocate vector".to_string())?;
        for _ in 0..k {
            out.push(T::take(r)?);
        }
        Ok(out)
    }
}
impl<T: Codec> Codec for Option<T> {
    fn put(&self, w: &mut Vec<u8>) {
        self.is_some().put(w);
        if let Some(x) = self {
            x.put(w);
        }
    }
    fn take(r: &mut &[u8]) -> Result<Self, String> {
        Ok(if bool::take(r)? {
            Some(T::take(r)?)
        } else {
            None
        })
    }
}
impl<const K: usize> Codec for [u64; K] {
    const MIN_BYTES: usize = K * u64::MIN_BYTES;

    fn put(&self, w: &mut Vec<u8>) {
        for x in self {
            x.put(w);
        }
    }
    fn take(r: &mut &[u8]) -> Result<Self, String> {
        let mut a = [0; K];
        for x in &mut a {
            *x = u64::take(r)?;
        }
        Ok(a)
    }
}
macro_rules! tuple {
    ($($name:ident),+) => {
        impl<$($name: Codec),+> Codec for ($($name,)+) {
            const MIN_BYTES: usize = 0 $(+ $name::MIN_BYTES)+;

            #[allow(non_snake_case)]
            fn put(&self, w: &mut Vec<u8>) {
                let ($($name,)+) = self;
                $($name.put(w);)+
            }
            fn take(r: &mut &[u8]) -> Result<Self, String> {
                Ok(($($name::take(r)?,)+))
            }
        }
    };
}
tuple!(A, B);
tuple!(A, B, C);
tuple!(A, B, C, D);
tuple!(A, B, C, D, E);
tuple!(A, B, C, D, E, F, G, H, I);

// Each entry includes the effect of the following words in a stripe.
const fn crc32_tables(stride: usize) -> [[u32; 256]; 4] {
    let mut t = [[0u32; 256]; 4];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut row = 0;
        // Shift by the gap to the next stripe, then one byte per row.
        let mut bits = 32 * (stride - 1) + 8;
        while row < 4 {
            while bits > 0 {
                c = (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg());
                bits -= 1;
            }
            t[row][i] = c;
            bits = 8;
            row += 1;
        }
        i += 1;
    }
    t
}

const LANES: usize = 8;
static CRC32_TABLES: [[u32; 256]; 4] = crc32_tables(1);
static STRIPE_TABLES: [[u32; 256]; 4] = crc32_tables(LANES);

#[inline]
fn advance(word: u32, t: &[[u32; 256]; 4]) -> u32 {
    t[3][(word & 0xff) as usize]
        ^ t[2][((word >> 8) & 0xff) as usize]
        ^ t[1][((word >> 16) & 0xff) as usize]
        ^ t[0][(word >> 24) as usize]
}

/// CRC-32 (IEEE 802.3, reflected, as in zlib). No alignment requirement.
pub fn crc32(data: &[u8]) -> u32 {
    let (words, tail) = data.as_chunks::<4>();
    let (stripes, remaining) = words.as_chunks::<LANES>();
    let mut c = !0u32;
    if let Some((last, body)) = stripes.split_last() {
        // In the reflected CRC each word maps c to G(c ^ word), with G
        // linear over XOR. Each lane advances by G^LANES independently.
        let mut lanes = [0u32; LANES];
        lanes[0] = c;
        for stripe in body {
            for (v, &word) in lanes.iter_mut().zip(stripe) {
                *v = advance(*v ^ u32::from_le_bytes(word), &STRIPE_TABLES);
            }
        }
        // The last stripe gives each lane its remaining power of G in order.
        c = 0;
        for (v, &word) in lanes.into_iter().zip(last) {
            c = advance(c ^ v ^ u32::from_le_bytes(word), &CRC32_TABLES);
        }
    }
    for &word in remaining {
        c = advance(c ^ u32::from_le_bytes(word), &CRC32_TABLES);
    }
    for &b in tail {
        c = (c >> 8) ^ CRC32_TABLES[0][((c ^ u32::from(b)) & 0xff) as usize];
    }
    !c
}

#[cfg(test)]
mod tests {
    #[test]
    fn crc32_matches_zlib() {
        assert_eq!(super::crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(super::crc32(b""), 0);
        // Source: P-031 slice-by-4 CRC-32 regression across every remainder mod 4.
        fn ref_crc32(data: &[u8]) -> u32 {
            let mut c = !0u32;
            for &b in data {
                c ^= u32::from(b);
                for _ in 0..8 {
                    c = (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg());
                }
            }
            !c
        }
        for len in 0..=33 {
            let buf: Vec<u8> = (0..len).map(|i| (i * 37 + 13) as u8).collect();
            assert_eq!(super::crc32(&buf), ref_crc32(&buf), "len={len}");
        }
        let big: Vec<u8> = (0..4099).map(|i| ((i * 131) ^ (i >> 3)) as u8).collect();
        assert_eq!(super::crc32(&big), ref_crc32(&big));
        // Unaligned subslices crossing the first, second and later stripes.
        for start in 0..32 {
            for len in (0..=99).chain(4000..=4067) {
                let slice = &big[start..start + len];
                assert_eq!(super::crc32(slice), ref_crc32(slice), "{start}..+{len}");
            }
        }
    }

    use super::*;

    #[test]
    fn impossible_counts_are_rejected_before_reading_the_payload() {
        fn reject<T: Codec>(count: usize, payload: usize) {
            let mut encoded = Vec::new();
            count.put(&mut encoded);
            encoded.resize(8 + payload, 0);
            let mut rest = encoded.as_slice();
            assert_eq!(
                Vec::<T>::take(&mut rest).err().as_deref(),
                Some("snapshot: truncated")
            );
            assert_eq!(rest.len(), payload);
        }
        reject::<f64>(64, 511);
        reject::<i64>(32, 32);
        reject::<usize>(usize::MAX, 8);
        reject::<(usize, f64)>(32, 511);
        reject::<(usize, usize, f64, f64, f64, f64, f64, f64, f64)>(1024, 1024);
        reject::<[u64; 3]>(8, 191);
        reject::<Vec<u8>>(4, 31);
        reject::<(Option<f64>, bool)>(9, 17);
    }

    #[test]
    fn encoded_width_is_not_the_in_memory_stride() {
        fn check<T: Codec>(items: Vec<T>) {
            let mut data = Vec::new();
            items.put(&mut data);
            let mut r = data.as_slice();
            let read = Vec::<T>::take(&mut r).unwrap();
            assert!(r.is_empty());
            let mut out = Vec::new();
            read.put(&mut out);
            assert_eq!(out, data);
        }
        check::<f64>(vec![]);
        check(vec![(3usize, 1u8); 73]);
        check(vec![None::<u64>; 32]);
        check(vec![(None::<f64>, false), (Some(-0.0), true)]);
        check(vec![Vec::<u64>::new(), vec![1], vec![2, 3]]);
        check(vec![[1u64; 3]; 7]);
        check(vec![f64::from_bits(0x7ff8000000000001), -0.0]);
    }

    #[test]
    fn roundtrip_and_truncation() {
        let value: (Vec<(usize, f64)>, Option<Vec<i64>>, bool) =
            (vec![(3, -0.0), (7, f64::NAN)], Some(vec![-1, 5]), true);
        let mut w = Vec::new();
        value.put(&mut w);
        let mut r = w.as_slice();
        let back = <(Vec<(usize, f64)>, Option<Vec<i64>>, bool)>::take(&mut r).unwrap();
        assert!(r.is_empty());
        assert_eq!(back.0[0].0, 3);
        assert_eq!(back.0[0].1.to_bits(), (-0.0f64).to_bits());
        assert!(back.0[1].1.is_nan());
        assert_eq!(back.1, Some(vec![-1, 5]));
        let mut short = &w[..w.len() - 1];
        assert!(<(Vec<(usize, f64)>, Option<Vec<i64>>, bool)>::take(&mut short).is_err());
    }
}
