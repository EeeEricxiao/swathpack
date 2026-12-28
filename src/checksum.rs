//! IEEE CRC-32 for unintentional file damage. This provides no authentication.

const fn table() -> [u32; 256] {
    let mut values = [0; 256];
    let mut i = 0;
    while i < 256 {
        let mut x = i as u32;
        let mut j = 0;
        while j < 8 {
            x = (x >> 1) ^ (0xedb8_8320 & 0u32.wrapping_sub(x & 1));
            j += 1;
        }
        values[i] = x;
        i += 1;
    }
    values
}
const TABLE: [u32; 256] = table();

pub(crate) fn crc32(data: &[u8]) -> u32 {
    !data
        .iter()
        .fold(!0u32, |c, &b| TABLE[((c as u8) ^ b) as usize] ^ (c >> 8))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn known_values() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        assert_eq!(crc32(b""), 0);
    }
}
